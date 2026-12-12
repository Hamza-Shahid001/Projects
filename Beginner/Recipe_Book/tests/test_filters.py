"""Hard-filter tests (FR-8, FR-9, NFR-1). The SQL candidate filter is checked against an independent
Python implementation of SPECIFICATION.md 7.1 on the sample collection."""

import sqlite3
from contextlib import closing

import pytest

from recipe_rag.models import StructuredQuery
from recipe_rag.query.filters import (
    candidate_ids,
    exclusion_groups,
    expand_exclusions,
    normalize_query,
    parse_exclusion_groups,
)


def reference_match(recipe, query):
    """Spec 7.1 written out in plain Python. Deliberately shares no code with the SQL path."""
    excluded = expand_exclusions(query.exclude_ingredients)
    if set(recipe.ingredient_names) & excluded:
        return False
    if set(query.exclude_ingredients) & set(recipe.allergen_tags + recipe.contains_tags):
        return False
    if not set(query.include_ingredients) <= set(recipe.ingredient_names):
        return False
    if not set(query.dietary) <= set(recipe.dietary_tags):
        return False
    if query.max_minutes is not None and (recipe.total_minutes is None or recipe.total_minutes > query.max_minutes):
        return False
    if query.cuisine and recipe.cuisine not in query.cuisine:
        return False
    if query.meal_type and recipe.meal_type != query.meal_type:
        return False
    return True


def sql_candidates(store, query):
    normalized = normalize_query(query)
    with closing(sqlite3.connect(store.sqlite_path)) as conn:
        return set(candidate_ids(conn, normalized, expand_exclusions(normalized.exclude_ingredients)))


QUERIES = [
    StructuredQuery(exclude_ingredients=["dairy"]),
    StructuredQuery(dietary=["vegan"]),
    StructuredQuery(dietary=["vegan"], exclude_ingredients=["tree-nut"], max_minutes=30),
    StructuredQuery(include_ingredients=["chicken thigh"]),
    StructuredQuery(include_ingredients=["chickpea"], exclude_ingredients=["egg"]),
    StructuredQuery(max_minutes=20),
    StructuredQuery(cuisine=["indian"]),
    StructuredQuery(meal_type="breakfast", exclude_ingredients=["dairy", "egg"]),
    StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"]),  # impossible on purpose
    StructuredQuery(exclude_ingredients=["meat", "fish"], dietary=["vegetarian"]),
]


@pytest.mark.parametrize("query", QUERIES, ids=lambda q: "|".join(
    part for part in [
        ",".join(q.include_ingredients) and "inc=" + ",".join(q.include_ingredients),
        ",".join(q.exclude_ingredients) and "exc=" + ",".join(q.exclude_ingredients),
        ",".join(q.dietary) and "diet=" + ",".join(q.dietary),
        q.max_minutes is not None and f"max={q.max_minutes}",
        ",".join(q.cuisine) and "cuisine=" + ",".join(q.cuisine),
        q.meal_type and f"meal={q.meal_type}",
    ] if part
))
def test_sql_filter_matches_reference_spec(sample_index, sample_recipes, query):
    expected = {rid for rid, recipe in sample_recipes.items() if reference_match(recipe, normalize_query(query))}
    assert sql_candidates(sample_index, query) == expected


def test_no_recipe_violating_an_exclusion_is_ever_a_candidate(sample_index, sample_recipes):
    """NFR-1: zero false positives on exclusion filters."""
    for term in ["dairy", "egg", "tree-nut", "gluten", "meat"]:
        query = StructuredQuery(exclude_ingredients=[term])
        for rid in sql_candidates(sample_index, query):
            recipe = sample_recipes[rid]
            names = set(recipe.ingredient_names)
            assert not names & expand_exclusions([term]), f"{rid} contains an excluded ingredient for {term}"
            assert term not in recipe.allergen_tags + recipe.contains_tags, f"{rid} is tagged {term}"


def test_dairy_exclusion_removes_milk_based_recipes(sample_index, sample_recipes):
    candidates = sql_candidates(sample_index, StructuredQuery(exclude_ingredients=["dairy"]))
    assert candidates, "expected some dairy-free recipes in the sample"
    assert len(candidates) < len(sample_recipes), "expected the dairy filter to remove something"
    for rid in candidates:
        assert "milk" not in sample_recipes[rid].allergen_tags


def test_missing_total_time_fails_closed_under_max_minutes(sample_index, sample_recipes):
    untimed = [rid for rid, recipe in sample_recipes.items() if recipe.total_minutes is None]
    candidates = sql_candidates(sample_index, StructuredQuery(max_minutes=10_000))
    assert not set(untimed) & candidates


def test_normalize_query_rejects_unknown_diet_and_meal():
    with pytest.raises(ValueError, match="unknown dietary filter: keto"):
        normalize_query(StructuredQuery(dietary=["keto"]))
    with pytest.raises(ValueError, match="unknown meal_type filter"):
        normalize_query(StructuredQuery(meal_type="brunch"))


def test_normalize_query_normalizes_names_and_dedupes():
    query = normalize_query(StructuredQuery(
        include_ingredients=["Chickpeas", "chickpea "],
        exclude_ingredients=["Dairy"],
        cuisine=["INDIAN"],
    ))
    assert query.include_ingredients == ["chickpea"]
    assert query.exclude_ingredients == ["dairy"]
    assert query.cuisine == ["indian"]


def test_exclusion_config_file_loads_as_lists():
    groups = exclusion_groups()
    assert {"dairy", "tree-nut", "peanut"} <= set(groups)
    assert "milk" in groups["dairy"]


@pytest.mark.parametrize("spec", ["milk", {"milk": 1}, ["milk", 3], None])
def test_malformed_alias_group_is_rejected(spec):
    with pytest.raises(ValueError, match="must be a list of ingredient names"):
        parse_exclusion_groups({"dairy": spec})


def test_alias_groups_are_configurable():
    groups = parse_exclusion_groups({"Sea Food": ["Prawn", "crab"]})
    assert groups == {"sea food": frozenset({"prawn", "crab"})}


def test_plain_name_does_not_match_a_compound_name():
    # Exclusion is by whole normalized name. "butter" must not remove "peanut butter" (SPEC 7.1).
    assert "peanut butter" not in expand_exclusions(["butter"])
    assert expand_exclusions(["peanut"]) >= {"peanut", "peanut butter"}


@pytest.mark.parametrize("term, member", [
    ("dairy", "milk"), ("dairy", "butter"), ("dairy", "cheese"), ("dairy", "yogurt"),
    ("dairy", "cream"), ("dairy", "ghee"), ("tree-nut", "almond"),
])
def test_alias_group_expands_to_members(term, member):
    assert member in expand_exclusions([term])
    assert term in expand_exclusions([term])
