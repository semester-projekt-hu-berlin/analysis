"""eval-context.yml: Firestore only through keyless auth, fold results encrypted with their own secret."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "eval-context.yml"


def test_no_service_account_key():
    assert "FIREBASE_SERVICE_ACCOUNT" not in WORKFLOW.read_text()


def test_fold_results_use_the_artifact_key():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    for name in ("fold", "report"):
        assert jobs[name]["env"]["EVAL_KEY_MATERIAL"] == "${{ secrets.EVAL_ARTIFACT_KEY }}", name


def test_fold_job_always_uses_workload_identity():
    steps = yaml.safe_load(WORKFLOW.read_text())["jobs"]["fold"]["steps"]
    auth = [s for s in steps if s.get("uses", "").startswith("google-github-actions/auth@")]
    assert len(auth) == 1
    assert "if" not in auth[0]
