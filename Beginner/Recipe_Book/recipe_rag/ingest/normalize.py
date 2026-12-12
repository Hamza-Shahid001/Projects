"""Normalization (FR-2, FR-5): casing, whitespace, ingredient names, and controlled vocabularies."""

from __future__ import annotations

import re
from functools import lru_cache

from recipe_rag.config import load_yaml
from recipe_rag.models import ALLOWED_ALLERGENS, ALLOWED_DIETARY, ALLOWED_MEAL_TYPES, Recipe

_SPACES = re.compile(r"\s+")


def clean(text: str) -> str:
    """Lowercase, collapse whitespace, and strip edge punctuation: ' Chicken  Thighs, ' -> 'chicken thighs'."""
    return _SPACES.sub(" ", text).strip(" .,;:").lower()


@lru_cache(maxsize=1)
def _synonyms() -> dict[str, str]:
    raw = load_yaml("ingredient_synonyms.yaml")
    return {clean(variant): clean(canonical) for variant, canonical in raw.items()}


def singularize(phrase: str) -> str:
    """Singularize the last word only: 'green onions' -> 'green onion', 'tomatoes' -> 'tomato'.

    Simple rules on purpose. Words that end in -ss, -us or -is are left alone, and the synonym
    map handles the irregular cases.
    """
    head, sep, last = phrase.rpartition(" ")
    if len(last) > 3 and last.endswith("ies"):
        last = last[:-3] + "y"
    elif len(last) > 3 and last.endswith("oes"):
        last = last[:-2]
    elif len(last) > 3 and last.endswith("s") and not last.endswith(("ss", "us", "is")):
        last = last[:-1]
    return head + sep + last


def normalize_name(raw_name: str) -> str:
    """Canonical ingredient name: synonym map first, then singular form, then synonym map again."""
    name = clean(raw_name)
    synonyms = _synonyms()
    if name in synonyms:
        return synonyms[name]
    singular = singularize(name)
    return synonyms.get(singular, singular)


def _vocabulary(values: list[str], allowed: frozenset[str], label: str) -> list[str]:
    cleaned = list(dict.fromkeys(clean(value) for value in values if clean(value)))
    unknown = [value for value in cleaned if value not in allowed]
    if unknown:
        raise ValueError(f"unknown {label}: {', '.join(unknown)}")
    return sorted(cleaned)


def normalize_recipe(recipe: Recipe) -> Recipe:
    """Return a normalized copy. Raises ValueError for values outside the controlled vocabularies."""
    if not recipe.title.strip():
        raise ValueError("title is empty")

    ingredients = []
    for ingredient in recipe.ingredients:
        name = normalize_name(ingredient.name)
        if not name:
            raise ValueError("an ingredient has an empty name")
        ingredients.append(ingredient.model_copy(update={"name": name, "raw": ingredient.raw.strip()}))

    instructions = [step.strip() for step in recipe.instructions if step.strip()]
    if not instructions:
        raise ValueError("no instructions")

    meal_type = clean(recipe.meal_type) if recipe.meal_type else None
    if meal_type and meal_type not in ALLOWED_MEAL_TYPES:
        raise ValueError(f"unknown meal_type: {recipe.meal_type}")

    # Times: total is prep + cook when both are known. Missing times stay null, never 0 (section 5.1).
    total = recipe.total_minutes
    if recipe.prep_minutes is not None and recipe.cook_minutes is not None:
        total = recipe.prep_minutes + recipe.cook_minutes

    return recipe.model_copy(update={
        "id": recipe.id.strip(),
        "title": recipe.title.strip(),
        "cuisine": (clean(recipe.cuisine) or None) if recipe.cuisine else None,
        "meal_type": meal_type,
        "total_minutes": total,
        "ingredients": ingredients,
        "ingredient_names": list(dict.fromkeys(ing.name for ing in ingredients)),
        "dietary_tags": _vocabulary(recipe.dietary_tags, ALLOWED_DIETARY, "dietary tag"),
        "allergen_tags": _vocabulary(recipe.allergen_tags, ALLOWED_ALLERGENS, "allergen tag"),
        "instructions": instructions,
        "tags": list(dict.fromkeys(clean(tag) for tag in recipe.tags if clean(tag))),
    })
