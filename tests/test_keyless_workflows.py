"""Firestore workflows use keyless auth only: no long-lived service-account JSON key."""

from pathlib import Path

import pytest
import yaml

WORKFLOWS = Path(__file__).resolve().parent.parent / ".github" / "workflows"
FIRESTORE_JOBS = [("analyze.yml", "analyze"), ("events.yml", "events"), ("seed.yml", "seed")]


@pytest.mark.parametrize("path", sorted(WORKFLOWS.glob("*.yml")), ids=lambda p: p.name)
def test_no_service_account_key(path):
    assert "FIREBASE_SERVICE_ACCOUNT" not in path.read_text()


@pytest.mark.parametrize(("workflow", "job"), FIRESTORE_JOBS)
def test_job_always_uses_workload_identity(workflow, job):
    spec = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"][job]
    assert spec["permissions"]["id-token"] == "write"
    steps = spec["steps"]
    auth = [i for i, s in enumerate(steps) if s.get("uses", "").startswith("google-github-actions/auth@")]
    assert len(auth) == 1
    assert "if" not in steps[auth[0]]
    # a missing variable fails the job before it authenticates
    checks = [i for i, s in enumerate(steps) if "GCP_WIF_PROVIDER and GCP_SERVICE_ACCOUNT" in s.get("run", "")]
    assert checks and checks[0] < auth[0]
    assert "if" not in steps[checks[0]]
    assert "exit 1" in steps[checks[0]]["run"]


@pytest.mark.parametrize(("workflow", "job"), FIRESTORE_JOBS)
def test_job_authenticates_after_all_installs(workflow, job):
    # install-time code must not see the Firestore credentials file
    steps = yaml.safe_load((WORKFLOWS / workflow).read_text())["jobs"][job]["steps"]
    auth = next(i for i, s in enumerate(steps) if s.get("uses", "").startswith("google-github-actions/auth@"))
    installs = [i for i, s in enumerate(steps) if "pip install" in s.get("run", "")]
    runs = [i for i, s in enumerate(steps) if "python -m analysis" in s.get("run", "")]
    assert installs and runs
    assert max(installs) < auth < min(runs)
