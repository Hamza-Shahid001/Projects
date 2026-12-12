import pytest

from recipe_rag.ingest.normalize import clean, normalize_name, normalize_recipe, singularize
from tests.helpers import make_recipe


@pytest.mark.parametrize("raw, expected", [
    ("  Chicken   Thighs ", "chicken thigh"),
    ("Parsley,", "parsley"),
    ("Green Onions", "green onion"),
    ("cloves", "clove"),
    ("chickpeas", "chickpea"),
    ("lentils", "lentil"),
    ("Tomatoes", "tomato"),
    ("scallion", "green onion"),
    ("all-purpose flour", "flour"),
    ("asparagus", "asparagus"),  # -us is not a plural
    ("hummus", "hummus"),
])
def test_normalize_name(raw, expected):
    assert normalize_name(raw) == expected


def test_clean_lowercases_and_collapses_whitespace():
    assert clean("  Olive\t  OIL ") == "olive oil"


def test_singularize_only_touches_last_word():
    assert singularize("rolled oats") == "rolled oat"
    assert singularize("berries") == "berry"


def test_normalize_recipe_lowercases_dedupes_and_totals_time():
    recipe = normalize_recipe(make_recipe(
        cuisine="  INDIAN ",
        meal_type="Dinner",
        tags=["Weeknight", "weeknight"],
        ingredients=[
            {"name": "Garlic", "raw": " 2 cloves garlic "},
            {"name": "garlic", "raw": "1 clove garlic"},
        ],
    ))
    assert recipe.cuisine == "indian"
    assert recipe.meal_type == "dinner"
    assert recipe.tags == ["weeknight"]
    assert recipe.ingredient_names == ["garlic"]
    assert recipe.ingredients[0].raw == "2 cloves garlic"
    assert recipe.total_minutes == 30


def test_total_minutes_is_null_when_a_time_is_missing():
    recipe = normalize_recipe(make_recipe(prep_minutes=None, cook_minutes=20, total_minutes=None))
    assert recipe.total_minutes is None


def test_unknown_dietary_tag_is_rejected():
    with pytest.raises(ValueError, match="unknown dietary tag: keto"):
        normalize_recipe(make_recipe(dietary_tags=["keto"]))


def test_unknown_meal_type_is_rejected():
    with pytest.raises(ValueError, match="unknown meal_type"):
        normalize_recipe(make_recipe(meal_type="brunch"))


def test_blank_ingredient_name_is_rejected():
    with pytest.raises(ValueError, match="empty name"):
        normalize_recipe(make_recipe(ingredients=[{"name": "   "}]))
