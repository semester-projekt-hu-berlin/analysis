# Agent rules · Meinungspuls

For AI agents (Claude Code, Codex, Copilot, Cursor, …) and people working in this repository. The sections
"Production" and "Costs" are the same in every repository of semester-projekt-hu-berlin: change them everywhere.

## Production

There is no staging. The GCP project `meinungspuls-hu` (Firestore `europe-west3`, Cloud Run, Cloud Scheduler) is
the live site: every command against it changes what users see.

- **Never push to `main`, never merge.** Work on a branch, open a pull request, leave the merge to a person. In
  `api` and `frontend` a push to `main` deploys to Cloud Run at once (Cloud Build; only `*.md`, `deploy/**`,
  `.env.example`, `.gitignore` and `LICENSE` are skipped).
- **Ask before you change production**, and say what changes and how to undo it: deploys, `gcloud` / `firebase`
  commands that create, update or delete, `gh workflow run`, secrets, IAM, schedules. `.claude/settings.json`
  blocks the destructive commands and asks for the rest. Do not get around it with another tool, a script or a
  REST call.
- **Never delete or bulk-rewrite data** (documents, collections, backfills, `reaggregate`) without an explicit OK
  and an estimate of its reads and writes. Deleted data cannot be restored.
- **Firestore TTL deletes for good.** Never run `firebase deploy --only firestore:indexes` without
  `python3 firestore-plan.py` in `infrastructure` first: the file declares a TTL policy on `comments.expiresAt`
  that is not live, and a full deploy would turn it on.
- **Firestore limits per document:** 1 MiB, 40,000 index entries, 500 writes per commit, about 1 write per second.
  A map or array that grows with the data (entity ids, days, aliases) must be split across documents or exempted
  from indexing in `infrastructure/firestore.indexes.json` before it ships. On 17 Dec 2026 `meta/registry` hit the
  index limit and five analysis runs failed. `python3 capacity.py` in `infrastructure` shows the headroom.
- **Data contract first:** change `infrastructure/SCHEMA.md` before code that reads or writes a new field.
- **Secrets:** never print, log, commit or paste keys and tokens (`FIREBASE_SERVICE_ACCOUNT`, Secret Manager).
- **Check after a change:** watch the next run or deploy (`gh run list`, `gh run view --log-failed`) and report a
  failure with its log line.

## Costs

The whole stack is meant to stay in free tiers, and a budget alert watches the monthly spend. Keep it there:

- **Firestore** (free per day: 50,000 reads, 20,000 writes, 20,000 deletes). All components share the daily
  budget in `meta/budget` (60,000 writes, 200,000 reads; protocol in SCHEMA.md). Never scan a whole collection
  (`comments`, `mentions`, `entities`) in a run or a request: use the incremental paths (`meta/active`,
  `meta/registry`, field masks, `batch_get`, count aggregations at 1 read per 1,000 entries). A pull request that
  adds a query states its reads and writes per run or request. Do not raise the budget limits to go faster.
- **Pipeline runs:** do not dispatch extra runs (`gh workflow run`) to catch up. The scheduled runs work through
  a backlog within the daily budget.
- **Cloud Run** stays `--min-instances=0 --cpu-throttling` (CPU billed only during requests), max 3 instances
  (api) and 2 (frontend). No minimum instances, no always-on CPU, no larger CPU or memory without asking.
- **Caches carry the read path** (API in memory and on the CDN, frontend `"use cache"` and Firebase Hosting CDN).
  Do not shorten cache lifetimes or add Firestore writes per anonymous request.
- **Cloud Scheduler** has 3 jobs, the free tier (3 per billing account). Extend an existing job or endpoint
  instead of adding a fourth.
- **Artifact Registry**: 0.5 GB free; the cleanup policy keeps the 2 newest images (`api/deploy/artifact-cleanup.json`).
- **GitHub Actions**: `analysis` and `crawler` are public (free minutes). `api`, `frontend` and `infrastructure`
  are private and share 2,000 free minutes a month: keep CI short, no new schedules or matrix jobs there.
- **LLM calls**: event texts use `claude-haiku-5-5` with at most 40 requests per run (`llm_max_requests` in
  `analysis/events.py`). No larger model, higher cap or new LLM call without asking.
- **No new paid service** (API, database, monitoring, hosting) without asking.

## This repository: analysis

- Runs in GitHub Actions: `analyze.yml` twice a day (Cloud Scheduler `meinungspuls-analyze` dispatches it through
  the api; the GitHub `schedule` is a fallback), plus `events.yml` and `seed.yml`. One pipeline at a time
  (`concurrency: analysis`).
- `python -m analysis …` with `GOOGLE_APPLICATION_CREDENTIALS` or `FIREBASE_SERVICE_ACCOUNT` writes to production.
  Develop against the tests, which use fakes and no cloud: `pytest -q`, `ruff check .`, `ruff format --check .`.
- Each run stops at its share of the budget (30,000 writes, 120,000 reads a day) and keeps a reserve for
  aggregation. `reaggregate`, `rescore`, `relink` and backfills run as jobs within that budget: never raise the
  limits or `LIMIT` to finish sooner.
- Entities found only in Firestore live in `meta/registry` (+ `meta/registry_1`, …). Its `entities` map is exempt
  from indexing; a new growing map or array in a `meta` document needs the same (see "Production").
