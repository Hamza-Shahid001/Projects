"""Shared fixtures: a sample index built once per test module, and the normalized sample recipes."""

import hashlib
import json

import pytest

from recipe_rag.config import ROOT
from recipe_rag.ingest.indexer import IndexStore
from recipe_rag.ingest.pipeline import build_recipe, run_ingest
from recipe_rag.ingest.tagger import load_rules

SAMPLE_DIR = ROOT / "data" / "recipes" / "sample"


def fake_embed(texts):
    """Deterministic 8-dimensional vectors, so tests never download a model."""
    return [[b / 255 for b in hashlib.sha256(t.encode("utf-8")).digest()[:8]] for t in texts]


@pytest.fixture(scope="module")
def sample_index(tmp_path_factory):
    base = tmp_path_factory.mktemp("sample_index")
    store = IndexStore(base / "recipes.db", base / "chroma")
    report = run_ingest(SAMPLE_DIR, store, fake_embed)
    assert len(report.added) == 20
    return store


@pytest.fixture(scope="module")
def sample_recipes():
    """The 20 sample recipes after validation, normalization and tagging (the same path ingest uses)."""
    rules = load_rules()
    raw_records = json.loads((SAMPLE_DIR / "sample_recipes.json").read_text(encoding="utf-8"))
    recipes = [build_recipe(raw, "sample", rules)[0] for raw in raw_records]
    return {recipe.id: recipe for recipe in recipes}
