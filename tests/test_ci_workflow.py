"""CI runs once per push: push only for main, pull_request for every other branch (no duplicate runs)."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "ci.yml"


def triggers() -> dict:
    return yaml.safe_load(WORKFLOW.read_text())[True]  # YAML 1.1 reads the key `on` as True


def test_push_runs_only_for_main():
    push = triggers()["push"]
    assert push["branches"] == ["main"]
    assert "branches-ignore" not in push


def test_pull_request_runs_for_every_branch():
    pull_request = triggers()["pull_request"]
    assert "branches" not in pull_request
    assert "branches-ignore" not in pull_request
