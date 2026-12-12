"""Every advisory the CI audit ignores has a reachability review and an expiry, and expires for real."""

from __future__ import annotations

import datetime as dt
import sys
import tomllib
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "scripts"))

import audit_ignores  # noqa: E402

D = dt.date


def entry(**kw) -> dict:
    base = {"id": "X-1", "package": "pkg", "version": "1.0", "reviewed": D(2026, 1, 1), "expires": D(2026, 3, 1)}
    return base | kw


def test_workflow_has_no_hard_coded_ignores():
    workflow = (ROOT / ".github" / "workflows" / "ci.yml").read_text()
    assert "--ignore-vuln" not in workflow
    assert "scripts/audit_ignores.py" in workflow


def test_every_entry_is_reviewed_and_expires():
    entries = tomllib.loads(audit_ignores.IGNORES.read_text())["ignore"]
    assert entries
    for e in entries:
        assert e["review"].strip() and isinstance(e["reachable"], bool)
        assert 0 < (e["expires"] - e["reviewed"]).days <= audit_ignores.MAX_DAYS


def test_unexpired_entry_for_the_pinned_version_is_ignored():
    keep, dropped = audit_ignores.active([entry()], {"pkg": "1.0"}, D(2026, 3, 1))
    assert keep == ["X-1"] and dropped == []


def test_expired_entry_is_dropped():
    keep, dropped = audit_ignores.active([entry()], {"pkg": "1.0"}, D(2026, 3, 2))
    assert keep == [] and "expired" in dropped[0]


def test_entry_for_an_older_pin_is_dropped():
    keep, _ = audit_ignores.active([entry()], {"pkg": "2.0"}, D(2026, 2, 1))
    assert keep == []


def test_too_long_review_window_is_dropped():
    keep, _ = audit_ignores.active([entry(expires=D(2027, 1, 1))], {"pkg": "1.0"}, D(2026, 2, 1))
    assert keep == []


def test_pins_reads_the_hashed_lock():
    assert audit_ignores.pins("Transformers==4.57.6 \\\n    --hash=sha256:ab\n")["transformers"] == "4.57.6"
