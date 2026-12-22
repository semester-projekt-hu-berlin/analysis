"""A failed analysis run opens a GitHub issue (analyze.yml, job `alert`)."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "analyze.yml"


def test_failed_analysis_opens_an_issue():
    jobs = yaml.safe_load(WORKFLOW.read_text())["jobs"]
    alert = jobs["alert"]
    assert alert["needs"] == "analyze"
    # without always() the job is skipped together with the failed job it reports on
    assert "always()" in alert["if"] and "needs.analyze.result == 'failure'" in alert["if"]
    assert alert["permissions"] == {"issues": "write"}
    assert "gh issue create" in alert["steps"][0]["run"]
    # only the alert may write to the repository's issues
    assert "issues" not in jobs["analyze"]["permissions"]
