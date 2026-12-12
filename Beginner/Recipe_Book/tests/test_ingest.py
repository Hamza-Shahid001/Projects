"""Integration tests: ingest real files into a temporary index with a fake (offline) embedder."""

import hashlib
import json
import shutil

import pytest

from recipe_rag.config import ROOT
from recipe_rag.ingest.indexer import IndexStore
from recipe_rag.ingest.pipeline import run_ingest

SAMPLE_DIR = ROOT / "data" / "recipes" / "sample"
SAMPLE_FILE = "sample_recipes.json"


def fake_embed(texts):
    """Deterministic 8-dimensional vectors, so tests never download a model."""
    return [[b / 255 for b in hashlib.sha256(t.encode("utf-8")).digest()[:8]] for t in texts]


@pytest.fixture
def store(tmp_path):
    return IndexStore(tmp_path / "index" / "recipes.db", tmp_path / "index" / "chroma")


@pytest.fixture
def source(tmp_path):
    dst = tmp_path / "recipes"
    shutil.copytree(SAMPLE_DIR, dst)
    return dst


def sample_path(source):
    return source / SAMPLE_FILE  # shutil.copytree(SAMPLE_DIR, source) puts the file directly in source


def load_sample(source):
    return json.loads(sample_path(source).read_text(encoding="utf-8"))


def save_sample(source, records):
    sample_path(source).write_text(json.dumps(records), encoding="utf-8")


def test_first_run_adds_all_20_sample_recipes(source, store):
    report = run_ingest(source, store, fake_embed)
    assert len(report.added) == 20
    assert report.skipped == []
    stats = store.stats()
    assert stats["recipes"] == 20
    assert stats["vectors"] == 20


def test_rerun_on_unchanged_data_writes_nothing(source, store):
    run_ingest(source, store, fake_embed)
    report = run_ingest(source, store, fake_embed)
    assert report.added == [] and report.updated == [] and report.removed == []
    assert len(report.unchanged) == 20
    assert store.stats()["recipes"] == 20


def test_changed_recipe_is_updated_and_others_untouched(source, store):
    run_ingest(source, store, fake_embed)
    records = load_sample(source)
    records[0]["instructions"].append("Serve warm.")
    save_sample(source, records)
    report = run_ingest(source, store, fake_embed)
    assert report.updated == ["rcp_0001"]
    assert len(report.unchanged) == 19


def test_removed_recipe_is_deleted_from_index(source, store):
    run_ingest(source, store, fake_embed)
    records = load_sample(source)
    save_sample(source, [r for r in records if r["id"] != "rcp_0001"])
    report = run_ingest(source, store, fake_embed)
    assert report.removed == ["rcp_0001"]
    assert store.stats()["recipes"] == 19
    assert store.stats()["vectors"] == 19


def test_invalid_record_is_skipped_and_ingest_continues(source, store):
    records = load_sample(source)
    records.append({"id": "rcp_9999", "title": "  ", "ingredients": [{"name": "egg"}], "instructions": ["x"]})
    save_sample(source, records)
    report = run_ingest(source, store, fake_embed)
    assert len(report.added) == 20
    assert len(report.skipped) == 1
    assert "title is empty" in report.skipped[0][1]


def test_broken_file_is_skipped_and_others_still_ingest(source, store):
    (source / "broken.json").write_text("[{", encoding="utf-8")
    report = run_ingest(source, store, fake_embed)
    assert len(report.added) == 20
    assert any(where.endswith("broken.json") for where, _ in report.skipped)


def test_duplicate_id_across_files_is_skipped(source, store):
    records = load_sample(source)
    (source / "copy.json").write_text(json.dumps([records[0]]), encoding="utf-8")
    report = run_ingest(source, store, fake_embed)
    assert len(report.added) == 20
    assert any("duplicate id rcp_0001" in reason for _, reason in report.skipped)


def test_rebuild_starts_from_scratch(source, store):
    run_ingest(source, store, fake_embed)
    report = run_ingest(source, store, fake_embed, rebuild=True)
    assert len(report.added) == 20
    assert report.unchanged == []
    assert store.stats()["recipes"] == 20


def test_stats_report_tag_counts_from_sample(source, store):
    run_ingest(source, store, fake_embed)
    stats = store.stats()
    assert stats["tags"]["dietary"]["vegan"] >= 1
    assert stats["tags"]["allergen"]["milk"] >= 1
    assert stats["tags"]["contains"]["meat"] >= 1
    assert stats["ingredient_vocabulary"] > 20
