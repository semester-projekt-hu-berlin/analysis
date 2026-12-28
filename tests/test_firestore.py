from datetime import UTC, datetime, timedelta

import analysis.firestore as fsmod
from analysis import pipeline
from analysis.firestore import Firestore, Write, from_value, quote_field_path, to_value


def test_value_roundtrip():
    v = {"a": 1, "b": 1.5, "c": "x", "d": None, "e": [True, {"f": "g"}], "t": datetime(2026, 10, 22, tzinfo=UTC)}
    assert from_value(to_value(v)) == v


def test_quote_field_path():
    assert quote_field_path("coMentions.spd") == "coMentions.spd"
    assert quote_field_path("bySource.der-standard") == "bySource.`der-standard`"


class Resp:
    def __init__(self, code, body=None):
        self.status_code = code
        self._body = body or {}
        self.text = "Quota exceeded." if code == 429 else str(body or "")

    def json(self):
        return self._body


class ThrottledSession:
    """Rejects commits with more than `limit` writes with 429."""

    def __init__(self, limit):
        self.limit = limit
        self.committed = []

    def post(self, url, json, timeout):
        writes = json["writes"]
        if len(writes) > self.limit:
            return Resp(429)
        self.committed.extend(writes)
        return Resp(200, {"writeResults": []})


def test_commit_splits_batches_on_429(monkeypatch):
    monkeypatch.setattr(fsmod.time, "sleep", lambda s: None)
    sess = ThrottledSession(limit=7)
    fs = Firestore(session=sess)
    fs.commit([Write(f"x/{i}", {"i": i}) for i in range(60)])
    assert len(sess.committed) == 60
    names = [w["update"]["name"].rsplit("/", 1)[1] for w in sess.committed]
    assert names == [str(i) for i in range(60)]


class RestSession:
    """In-memory Firestore REST API (batchGet, commit with preconditions, masks, increments).

    `lose`: document paths; the first commit touching each is applied, but its response is lost
    (network error), as after a timeout.
    """

    def __init__(self, docs, lose=()):
        self.docs = {p: dict(d) for p, d in docs.items()}
        self.times = dict.fromkeys(self.docs, "t0")
        self.lose = set(lose)
        self.clock = 0
        self.commits = 0

    def post(self, url, json, timeout):
        if url.endswith(":batchGet"):
            out = []
            for name in json["documents"]:
                p = name.split("/documents/", 1)[1]
                if p in self.docs:
                    fields = {k: to_value(v) for k, v in self.docs[p].items()}
                    out.append({"found": {"name": name, "fields": fields, "updateTime": self.times[p]}})
                else:
                    out.append({"missing": name})
            return Resp(200, out)
        assert url.endswith(":commit")
        writes = json["writes"]
        paths = []
        for w in writes:
            p = (w["update"]["name"] if "update" in w else w["delete"]).split("/documents/", 1)[1]
            paths.append(p)
            cur = w.get("currentDocument", {})
            if "updateTime" in cur and self.times.get(p) != cur["updateTime"]:
                return Resp(400, {"error": "FAILED_PRECONDITION"})
            if "exists" in cur and (p in self.docs) != cur["exists"]:
                return Resp(400 if cur["exists"] else 409, {"error": "precondition"})
        self.clock += 1
        self.commits += 1
        for w, p in zip(writes, paths, strict=True):
            if "delete" in w:
                self.docs.pop(p, None)
                continue
            data = {k: from_value(v) for k, v in w["update"].get("fields", {}).items()}
            if "updateMask" not in w:
                self.docs[p] = data
            else:
                doc = self.docs.setdefault(p, {})
                for k in w["updateMask"]["fieldPaths"]:
                    k = k.strip("`")
                    if k in data:
                        doc[k] = data[k]
            for t in w.get("updateTransforms", []):
                *head, last = t["fieldPath"].split(".")
                cur = self.docs.setdefault(p, {})
                for seg in head:
                    cur = cur.setdefault(seg, {})
                cur[last] = (cur.get(last) or 0) + from_value(t["increment"])
            self.times[p] = f"t{self.clock}"
        lost = self.lose.intersection(paths)
        if lost:
            self.lose -= lost
            raise ConnectionError("read timed out")
        return Resp(200, {"writeResults": [], "commitTime": f"t{self.clock}"})


def test_lost_commit_response_does_not_double_increments(monkeypatch):
    from analysis.budget import BUDGET_DOC, Budget
    from analysis.textutil import today_berlin

    monkeypatch.setattr(fsmod.time, "sleep", lambda s: None)
    today = today_berlin()
    counters = {"crawler": 5, "analysis": 7, "api": 0}
    sess = RestSession(
        {
            "meta/stats": {"mentions": 10},
            BUDGET_DOC: {"day": today, "writes": dict(counters), "reads": dict(counters)},
        },
        lose=["meta/stats", BUDGET_DOC],
    )
    fs = Firestore(session=sess)
    budget = Budget.load(fs)
    new = {"mentions": 3, "pos": 1, "neu": 1, "neg": 1, "scoreSum": 0.1}
    pipeline._commit_entity_changes(
        fs, {"spd": [("2026-11-09", None, new)]}, {("spd", "2026-11-09"): new}, {"spd": {}}, "2026-11-09"
    )
    assert sess.docs["meta/stats"]["mentions"] == 13
    assert sess.docs["entities/spd/days/2026-11-09"]["mentions"] == 3
    writes, reads = budget.run_writes + 1, budget.run_reads
    budget.record()
    assert budget.recorded
    assert sess.docs[BUDGET_DOC]["writes"]["analysis"] == 7 + writes
    assert sess.docs[BUDGET_DOC]["reads"]["analysis"] == 7 + reads
    assert sess.commits == 2  # each commit applied once, none retried


def test_commit_with_increments_is_retried_when_it_was_not_applied(monkeypatch):
    monkeypatch.setattr(fsmod.time, "sleep", lambda s: None)
    sess = RestSession({"meta/stats": {"mentions": 1}})
    real = sess.post
    calls = []

    def flaky(url, json, timeout):
        if url.endswith(":commit") and not calls:
            calls.append(1)
            return Resp(503)  # rejected before it was applied
        return real(url, json, timeout)

    sess.post = flaky
    fs = Firestore(session=sess)
    fs.commit_atomic([Write("meta/stats", {}, mask=[], increments={"mentions": 2})])
    assert sess.docs["meta/stats"]["mentions"] == 3


def test_commit_with_increments_rereads_after_a_concurrent_write(monkeypatch):
    monkeypatch.setattr(fsmod.time, "sleep", lambda s: None)
    sess = RestSession({"meta/stats": {"mentions": 1}})
    real = sess.post
    calls = []

    def racing(url, json, timeout):
        if url.endswith(":commit") and not calls:
            calls.append(1)
            real(
                url,
                {
                    "writes": [
                        {
                            "update": {"name": url.rsplit(":", 1)[0] + "/meta/stats", "fields": {}},
                            "updateMask": {"fieldPaths": []},
                            "updateTransforms": [{"fieldPath": "mentions", "increment": to_value(5)}],
                        }
                    ]
                },
                timeout,
            )
        return real(url, json, timeout)

    sess.post = racing
    fs = Firestore(session=sess)
    fs.commit_atomic([Write("meta/stats", {}, mask=[], increments={"mentions": 2})])
    assert sess.docs["meta/stats"]["mentions"] == 8


# ---------------------------------------------------------------------------- expiresAt backfill

PUB = datetime(2026, 9, 1, 12, tzinfo=UTC)


def _old_comments(n, **extra):
    return {
        f"comments/c{i:03d}": {"text": f"Kommentar {i}", "publishedAt": PUB + timedelta(hours=i), "day": "x", **extra}
        for i in range(n)
    }


def test_expiry_backfill_sets_published_plus_90_days_with_a_mask():
    from tests.fakes import FakeFirestore
    from tests.test_budget import big

    fs = FakeFirestore(_old_comments(3))
    before = {p: dict(d) for p, d in fs.docs.items()}
    out = pipeline.expiry_backfill(fs, budget=big(fs))
    assert out["done"] and out["written"] == 3 and out["scanned"] == 3
    comment_writes = [w for c in fs.commits for w in c if w.path.startswith("comments/")]
    assert len(comment_writes) == 3
    assert all(w.mask == ["expiresAt"] and w.exists is True for w in comment_writes)
    for p, d in before.items():
        assert fs.docs[p] == {**d, "expiresAt": d["publishedAt"] + timedelta(days=90)}
    assert "expiry" not in fs.docs.get("meta/analysis", {}).get("jobs", {})


def test_expiry_backfill_skips_comments_with_expires_at_and_a_rerun_writes_nothing():
    from tests.fakes import FakeFirestore
    from tests.test_budget import big

    fs = FakeFirestore(_old_comments(2))
    set_by_crawler = PUB + timedelta(days=1)
    fs.docs["comments/new"] = {"text": "neu", "publishedAt": PUB, "expiresAt": set_by_crawler}
    fs.docs["comments/nodate"] = {"text": "ohne Datum"}
    first = pipeline.expiry_backfill(fs, budget=big(fs))
    assert first["written"] == 2 and first["scanned"] == 4
    assert fs.docs["comments/new"]["expiresAt"] == set_by_crawler
    assert "expiresAt" not in fs.docs["comments/nodate"]
    mark = fs.ops_mark()
    second = pipeline.expiry_backfill(fs, budget=big(fs))
    assert second["done"] and second["written"] == 0
    assert fs.ops_summary(mark)["writes"] == {}


def test_expiry_backfill_stops_at_the_budget_and_resumes_from_its_cursor():
    from tests.fakes import FakeFirestore
    from tests.test_budget import big

    fs = FakeFirestore(_old_comments(5))
    budget = big(fs)
    calls = []
    budget.allows = lambda writes=0, reads=0: calls.append(writes) or len(calls) <= 2  # two pages only
    first = pipeline.expiry_backfill(fs, budget=budget, page=2)
    assert not first["done"] and "budget" in first["stopped"] and first["written"] == 4
    assert fs.docs["meta/analysis"]["jobs"]["expiry"]["cursor"] == "c003"
    assert "expiresAt" not in fs.docs["comments/c004"]
    mark = fs.ops_mark()
    second = pipeline.expiry_backfill(fs, budget=big(fs), page=2)
    assert second["done"] and second["written"] == 5 and second["scanned"] == 5
    assert fs.ops_summary(mark)["reads"]["comments"] == 1  # only c004, not the comments already done
    assert fs.ops_summary(mark)["writes"]["comments"] == 1
    assert "expiry" not in fs.docs["meta/analysis"]["jobs"]
    assert all("expiresAt" in d for p, d in fs.docs.items() if p.startswith("comments/"))


def test_queued_expiry_backfill_is_continued_by_run():
    from tests.fakes import FakeFirestore
    from tests.test_budget import big

    fs = FakeFirestore(_old_comments(3))
    pipeline.queue_job(fs, "expiry", {})
    out = pipeline.continue_jobs(fs, big(fs))
    assert out["expiry"]["done"] and out["expiry"]["written"] == 3
    assert "expiry" not in fs.docs["meta/analysis"]["jobs"]
