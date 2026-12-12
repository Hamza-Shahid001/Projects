"""M0 smoke tests: the package imports and the sample data is present and well-formed."""

import json
from pathlib import Path

import recipe_rag

ROOT = Path(__file__).resolve().parent.parent
SAMPLE_FILE = ROOT / "data" / "recipes" / "sample" / "sample_recipes.json"


def test_package_imports():
    assert recipe_rag.__version__ == "0.1.0"


def test_sample_data_has_20_recipes_with_required_fields():
    recipes = json.loads(SAMPLE_FILE.read_text(encoding="utf-8"))
    assert len(recipes) == 20
    ids = [r["id"] for r in recipes]
    assert len(set(ids)) == 20, "recipe ids must be unique"
    for r in recipes:
        assert r["title"].strip()
        assert len(r["ingredients"]) >= 1
        assert all(ing.get("name") for ing in r["ingredients"])
        assert len(r["instructions"]) >= 1
