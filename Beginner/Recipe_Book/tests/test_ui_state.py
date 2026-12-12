"""Tests for the page's plain helpers (FR-19). The Streamlit page itself is smoke-tested separately."""

from recipe_rag.models import StructuredQuery
from recipe_rag.ui.state import cuisine_options, ingredients_by_id, merge_filters, parse_list


def test_merge_adds_sidebar_choices_to_parsed_filters_without_duplicates():
    parsed = StructuredQuery(text="curry", dietary=["vegan"], include_ingredients=["lentil"])
    user = StructuredQuery(dietary=["vegan", "nut-free"], include_ingredients=["ginger"])
    merged = merge_filters(parsed, user)
    assert merged.dietary == ["vegan", "nut-free"]
    assert merged.include_ingredients == ["lentil", "ginger"]
    assert merged.text == "curry"


def test_time_limit_keeps_the_tighter_of_the_two():
    assert merge_filters(StructuredQuery(max_minutes=30), StructuredQuery(max_minutes=20)).max_minutes == 20
    assert merge_filters(StructuredQuery(max_minutes=15), StructuredQuery()).max_minutes == 15
    assert merge_filters(StructuredQuery(), StructuredQuery()).max_minutes is None


def test_meal_type_prefers_the_sidebar_then_the_parsed_value():
    assert merge_filters(StructuredQuery(meal_type="lunch"), StructuredQuery(meal_type="dinner")).meal_type == "dinner"
    assert merge_filters(StructuredQuery(meal_type="lunch"), StructuredQuery()).meal_type == "lunch"


def test_merge_keeps_text_when_the_parser_gave_none():
    assert merge_filters(StructuredQuery(), StructuredQuery(text="soup")).text == "soup"


def test_parse_list_trims_and_drops_empty_items():
    assert parse_list("chicken, lemon ,  ,") == ["chicken", "lemon"]
    assert parse_list("") == []


def test_cuisine_options_come_from_the_index(sample_index, tmp_path):
    options = cuisine_options(sample_index.sqlite_path)
    assert options == sorted(set(options)) and options  # distinct and sorted, and the sample has cuisines
    assert cuisine_options(tmp_path / "missing.db") == []


def test_ingredients_by_id_lists_names_for_known_recipes(sample_index, sample_recipes):
    rid, recipe = next(iter(sample_recipes.items()))
    names = ingredients_by_id(sample_index.sqlite_path, [rid])
    assert set(names[rid]) == set(recipe.ingredient_names)
    assert ingredients_by_id(sample_index.sqlite_path, []) == {}
