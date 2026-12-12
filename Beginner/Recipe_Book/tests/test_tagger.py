import pytest

from recipe_rag.ingest.normalize import normalize_recipe
from recipe_rag.ingest.tagger import apply_rules, load_rules, rules_from_mapping
from tests.helpers import make_recipe

RULES = load_rules()


def tag(recipe):
    return apply_rules(normalize_recipe(recipe), RULES)


def test_rules_file_loads_with_normalized_keys():
    assert "chicken thigh" in RULES
    assert "milk" in RULES
    assert "vegan" in RULES["milk"].not_diets


def test_chicken_is_derived_as_meat():
    result = tag(make_recipe(ingredients=[{"name": "chicken thigh"}]))
    assert result.recipe.contains_tags == ["meat"]


def test_contains_tags_are_union_over_ingredients():
    result = tag(make_recipe(ingredients=[{"name": "tamari"}, {"name": "feta"}, {"name": "rice"}]))
    assert result.recipe.contains_tags == ["dairy", "soy"]


def test_source_contains_tags_are_replaced_by_derived_ones():
    result = tag(make_recipe(ingredients=[{"name": "rice"}], contains_tags=["meat"]))
    assert result.recipe.contains_tags == []


def test_explicit_tag_contradicted_by_a_rule_is_removed():
    result = tag(make_recipe(ingredients=[{"name": "chicken"}], dietary_tags=["vegetarian"]))
    assert result.recipe.dietary_tags == []
    assert result.removed_dietary == ["vegetarian"]


def test_explicit_tag_stricter_than_the_rules_is_kept():
    # Rules say nothing about halal for chicken, so the declared halal claim survives.
    result = tag(make_recipe(ingredients=[{"name": "chicken"}], dietary_tags=["halal"]))
    assert result.recipe.dietary_tags == ["halal"]


@pytest.mark.parametrize("spec, message", [
    ({"forbids": ["vegan"]}, "unknown key"),          # old key name, now a typo
    ({"not": ["keto"]}, "unknown not value"),         # diet name outside the vocabulary
    ({"contains": ["poultry"]}, "unknown contains value"),
    ({"allergens": ["gluten"]}, "unknown allergens value"),
    ({"not": "vegan"}, "must be a list"),
    ("vegan", "must be a mapping"),
])
def test_bad_rules_are_rejected_at_load(spec, message):
    with pytest.raises(ValueError, match=message):
        rules_from_mapping({"chicken": spec})


def test_chicken_removes_vegan_and_vegetarian_claims():
    result = tag(make_recipe(
        ingredients=[{"name": "chicken thigh"}],
        dietary_tags=["vegan", "vegetarian", "gluten-free"],
    ))
    assert result.recipe.dietary_tags == ["gluten-free"]
    assert sorted(result.removed_dietary) == ["vegan", "vegetarian"]


def test_feta_adds_milk_allergen_and_removes_dairy_free_claim():
    result = tag(make_recipe(
        ingredients=[{"name": "feta"}],
        dietary_tags=["dairy-free", "vegetarian"],
    ))
    assert result.recipe.dietary_tags == ["vegetarian"]
    assert result.recipe.allergen_tags == ["milk"]
    assert result.added_allergens == ["milk"]


def test_explicit_allergen_tags_are_kept_and_merged():
    result = tag(make_recipe(ingredients=[{"name": "egg"}], allergen_tags=["wheat"]))
    assert result.recipe.allergen_tags == ["egg", "wheat"]


def test_rules_never_add_a_dietary_tag():
    result = tag(make_recipe(ingredients=[{"name": "lentil"}], dietary_tags=[]))
    assert result.recipe.dietary_tags == []


def test_unknown_ingredient_leaves_tags_unchanged():
    result = tag(make_recipe(ingredients=[{"name": "mystery root"}], dietary_tags=["vegan"]))
    assert result.recipe.dietary_tags == ["vegan"]
    assert result.removed_dietary == []


def test_optional_ingredient_still_triggers_rules():
    result = tag(make_recipe(
        ingredients=[{"name": "rice"}, {"name": "parmesan", "optional": True}],
        dietary_tags=["vegan"],
    ))
    assert result.recipe.dietary_tags == []
