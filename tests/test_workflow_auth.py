"""Workflows authenticate to Google Cloud keylessly only: no long-lived service-account key."""

from pathlib import Path

WORKFLOWS = sorted((Path(__file__).resolve().parent.parent / ".github" / "workflows").glob("*.yml"))
GCP_JOBS = ["analyze.yml", "events.yml", "seed.yml", "eval-context.yml"]


def test_no_workflow_uses_the_service_account_key():
    assert WORKFLOWS
    for wf in WORKFLOWS:
        assert "FIREBASE_SERVICE_ACCOUNT" not in wf.read_text(), wf.name


def test_firestore_jobs_always_use_workload_identity():
    for name in GCP_JOBS:
        lines = (WORKFLOWS[0].parent / name).read_text().splitlines()
        auth = [i for i, ln in enumerate(lines) if "uses: google-github-actions/auth@" in ln]
        assert auth, name
        for i in auth:  # the auth step is unconditional
            assert "if:" not in lines[i - 1], (name, lines[i - 1])


def test_eval_context_has_its_own_key():
    text = (WORKFLOWS[0].parent / "eval-context.yml").read_text()
    assert text.count("EVAL_KEY_MATERIAL: ${{ secrets.EVAL_KEY }}") == 2
