"""The analyze workflow saves the Wikidata cache by content hash, only when it changed (cache churn)."""

from pathlib import Path

import yaml

WORKFLOW = Path(__file__).resolve().parent.parent / ".github" / "workflows" / "analyze.yml"


def steps() -> list[dict]:
    return yaml.safe_load(WORKFLOW.read_text())["jobs"]["analyze"]["steps"]


def by_name(name: str) -> dict:
    return next(s for s in steps() if s.get("name") == name)


def test_wikidata_cache_is_never_keyed_by_run_id():
    assert "run_id" not in WORKFLOW.read_text()
    wikidata = [s for s in steps() if ".cache" in str(s.get("with", {}).get("path", "")).split()]
    assert [s["uses"].split("@")[0] for s in wikidata] == ["actions/cache/restore", "actions/cache/save"]


def test_wikidata_cache_is_saved_only_when_its_hash_changed():
    restore = by_name("Restore Wikidata lookups")
    save = by_name("Save Wikidata lookups")
    assert restore["with"]["restore-keys"] == "wikidata-"
    assert save["with"]["key"] == "wikidata-${{ hashFiles('.cache/**') }}"
    assert (
        f"steps.{restore['id']}.outputs.cache-matched-key != format('wikidata-{{0}}', hashFiles('.cache/**'))"
        in (save["if"])
    )
    assert steps().index(save) > steps().index(by_name("Analyze"))


def test_model_cache_is_unchanged():
    models = by_name("Cache models (Hugging Face, ONNX exports, Flair)")
    assert models["uses"] == "actions/cache@55cc8345863c7cc4c66a329aec7e433d2d1c52a9"
    assert models["with"]["key"] == "models-v5-bert-ner-mdeberta-nli-news-sentiment-ft3-onnx1"
    assert models["with"]["restore-keys"] == "models-"
