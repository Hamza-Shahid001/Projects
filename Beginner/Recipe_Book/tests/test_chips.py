"""Filter chip tests (FR-14). Pure logic; no UI is involved."""

import pytest

from recipe_rag.models import StructuredQuery
from recipe_rag.query.chips import filter_chips, filters_applied_line, remove_chip
from recipe_rag.retrieval.hybrid import retrieve
from tests.conftest import fake_embed


def test_chips_show_each_active_filter_in_display_form():
    query = StructuredQuery(text="lentil curry", include_ingredients=["lentil"], dietary=["vegan"],
                            max_minutes=20, cuisine=["indian"], meal_type="dinner")
    texts = [chip.text for chip in filter_chips(query)]
    assert texts == ["with lentil", "vegan", "≤20 min", "indian", "dinner"]


def test_free_text_alone_produces_no_chips():
    assert filter_chips(StructuredQuery(text="soup")) == []
    assert filters_applied_line(StructuredQuery(text="soup")) == ""


def test_filters_applied_line_matches_the_spec_example():
    query = StructuredQuery(text="curry", dietary=["vegan"], max_minutes=20)
    assert filters_applied_line(query) == "Filters applied: vegan, ≤20 min"


def test_exclusions_are_shown_as_no_ingredient():
    chips = filter_chips(StructuredQuery(exclude_ingredients=["dairy"]))
    assert [c.text for c in chips] == ["no dairy"]


def test_removing_a_chip_drops_only_that_constraint():
    query = StructuredQuery(text="curry", dietary=["vegan"], max_minutes=20)
    chip = next(c for c in filter_chips(query) if c.text == "vegan")
    after = remove_chip(query, chip.key)
    assert after.dietary == []
    assert after.max_minutes == 20
    assert after.text == "curry"
    assert query.dietary == ["vegan"]  # the original is untouched


def test_removing_an_unknown_chip_is_an_error():
    with pytest.raises(ValueError):
        remove_chip(StructuredQuery(dietary=["vegan"]), "dietary: halal")


def test_removing_a_chip_then_confirming_runs_the_relaxed_query(sample_index):
    query = StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"])
    assert retrieve(sample_index, query, fake_embed).no_match is True  # impossible as parsed

    chip = next(c for c in filter_chips(query) if c.text == "vegan")
    confirmed = remove_chip(query, chip.key)
    result = retrieve(sample_index, confirmed, fake_embed)
    assert result.no_match is False and result.hits


# ----- FR-14 override: the user can add a filter -------------------------------------------

from recipe_rag.query.chips import ADDABLE_KINDS, add_filter  # noqa: E402


def test_add_filter_appends_and_keeps_the_original_query():
    base = StructuredQuery(text="soup", dietary=["vegan"])
    updated = add_filter(base, "max_minutes", 25)
    assert updated.max_minutes == 25 and updated.dietary == ["vegan"]
    assert base.max_minutes is None


def test_add_filter_each_kind():
    query = StructuredQuery()
    query = add_filter(query, "include", "lentil")
    query = add_filter(query, "exclude", "dairy")
    query = add_filter(query, "dietary", "gluten-free")
    query = add_filter(query, "cuisine", " Indian ")
    query = add_filter(query, "meal_type", "dinner")
    assert query.include_ingredients == ["lentil"]
    assert query.exclude_ingredients == ["dairy"]
    assert query.dietary == ["gluten-free"]
    assert query.cuisine == ["indian"]
    assert query.meal_type == "dinner"
    assert set(ADDABLE_KINDS) == {"include", "exclude", "dietary", "max_minutes", "cuisine", "meal_type"}


@pytest.mark.parametrize("kind, value", [
    ("dietary", "keto"), ("meal_type", "brunch"), ("max_minutes", -1), ("color", "red"),
])
def test_add_filter_rejects_values_outside_the_vocabulary(kind, value):
    with pytest.raises(ValueError):
        add_filter(StructuredQuery(), kind, value)


def test_added_filter_shows_as_a_chip_that_can_be_removed():
    query = add_filter(StructuredQuery(text="curry"), "dietary", "vegan")
    chip = next(c for c in filter_chips(query) if c.text == "vegan")
    assert remove_chip(query, chip.key).dietary == []
