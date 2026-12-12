"""Shared test helpers."""

from __future__ import annotations

from typing import Any

from recipe_rag.models import Recipe


def raw_recipe(**overrides: Any) -> dict[str, Any]:
    """A valid raw recipe dict, with optional field overrides."""
    base: dict[str, Any] = {
        "id": "rcp_test",
        "title": "Test Dish",
        "cuisine": "Indian",
        "meal_type": "dinner",
        "prep_minutes": 10,
        "cook_minutes": 20,
        "ingredients": [{"raw": "1 cup rice", "name": "Rice", "quantity": 1, "unit": "cup"}],
        "dietary_tags": [],
        "allergen_tags": [],
        "instructions": ["Cook the rice."],
        "tags": [],
    }
    base.update(overrides)
    return base


def make_recipe(**overrides: Any) -> Recipe:
    return Recipe.model_validate(raw_recipe(**overrides))
