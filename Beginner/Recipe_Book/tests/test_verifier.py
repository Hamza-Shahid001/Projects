"""Constraint verifier tests (FR-17). Text checks use plain strings; the recipe check uses a hand-built map."""

import pytest

from recipe_rag.query.filters import expand_exclusions
from recipe_rag.query.verifier import VIOLATION_WARNING, verify_answer, with_violation_warning

DAIRY = expand_exclusions(["dairy"])  # milk, butter, cheese, yogurt, cream, ghee, feta, mozzarella, parmesan, plus "dairy"


def test_clean_answer_passes():
    report = verify_answer("Cook the lentils with cumin and lemon [rcp_0001].", DAIRY)
    assert report.ok and report.violations == [] and report.problems == []


def test_alias_member_in_the_answer_is_a_violation():
    report = verify_answer("Finish with a knob of butter [rcp_0001].", DAIRY)
    assert not report.ok
    assert "butter" in report.violations


def test_plural_form_is_caught():
    report = verify_answer("Add two eggs and a spoon of mayonnaise.", expand_exclusions(["egg"]))
    assert "egg" in report.violations


def test_dairy_free_wording_is_not_a_violation():
    report = verify_answer("This is a dairy-free curry.", DAIRY)
    assert report.ok


def test_word_boundaries_are_respected():
    # "egg" must not match inside "eggplant"
    report = verify_answer("Roast the eggplant and stir in the rice.", expand_exclusions(["egg"]))
    assert report.ok


def test_match_is_case_insensitive():
    report = verify_answer("Melt the BUTTER slowly.", DAIRY)
    assert "butter" in report.violations


@pytest.mark.parametrize("answer", ["Use cheese on top.", "Stir in the yogurt."])
def test_each_alias_member_is_checked(answer):
    assert not verify_answer(answer, DAIRY).ok


def test_recipe_listing_an_excluded_ingredient_is_a_violation_when_cited():
    listing = {"rcp_0002": ["lentil", "butter", "cumin"]}
    report = verify_answer("Try the lentil dish [rcp_0002].", DAIRY, recipe_ingredients=listing)
    assert not report.ok
    assert "recipe rcp_0002 lists excluded ingredient 'butter'" in report.problems


def test_uncited_recipe_is_not_checked():
    listing = {"rcp_0002": ["lentil", "butter"]}
    report = verify_answer("Try the lentil dish.", DAIRY, recipe_ingredients=listing)
    assert report.ok


def test_warning_is_appended_only_on_a_violation():
    clean = verify_answer("Plain answer.", DAIRY)
    assert with_violation_warning("Plain answer.", clean) == "Plain answer."

    dirty = verify_answer("Add butter.", DAIRY)
    shown = with_violation_warning("Add butter.", dirty)
    assert shown.startswith("Add butter.")
    assert VIOLATION_WARNING.split("(")[0] in shown
    assert "butter" in shown


def test_verifier_flags_a_seeded_violation_on_the_real_sample_index(sample_index, sample_recipes):
    """Every sample recipe that contains a dairy ingredient must be flagged when cited with its ingredient list."""
    dairy_recipes = [r for r in sample_recipes.values() if set(r.ingredient_names) & DAIRY]
    assert dairy_recipes, "sample data should contain dairy recipes for this test"
    for recipe in dairy_recipes:
        listing = {recipe.id: recipe.ingredient_names}
        report = verify_answer(f"Make {recipe.title} [{recipe.id}].", DAIRY, recipe_ingredients=listing)
        assert not report.ok, f"{recipe.id} has dairy but passed the verifier"
