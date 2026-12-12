"""Normalized recipe schema (SPECIFICATION.md section 5.1) and controlled vocabularies (section 5.2)."""

from __future__ import annotations

from pydantic import BaseModel, Field

ALLOWED_DIETARY = frozenset({
    "vegetarian", "vegan", "pescatarian", "gluten-free", "dairy-free",
    "nut-free", "egg-free", "soy-free", "halal", "kosher",
})
ALLOWED_ALLERGENS = frozenset({
    "peanut", "tree-nut", "milk", "egg", "wheat", "soy", "fish", "shellfish", "sesame",
})
ALLOWED_MEAL_TYPES = frozenset({
    "breakfast", "lunch", "dinner", "snack", "dessert", "drink",
})
# Ingredient categories used by config/dietary_rules.yaml (`contains`). Derived by the tagger (FR-6).
ALLOWED_CONTAINS = frozenset({
    "meat", "fish", "shellfish", "egg", "dairy", "gluten", "soy", "tree-nut", "peanut",
})


class Ingredient(BaseModel):
    raw: str = ""
    name: str
    quantity: float | None = None
    unit: str | None = None
    optional: bool = False


class Recipe(BaseModel):
    """A recipe after validation. Normalization and tagging fill in the derived fields."""

    id: str = Field(min_length=1)
    title: str = Field(min_length=1)
    source_file: str = ""
    content_hash: str = ""
    cuisine: str | None = None
    meal_type: str | None = None
    servings: int | None = None
    prep_minutes: int | None = None
    cook_minutes: int | None = None
    total_minutes: int | None = None
    ingredients: list[Ingredient] = Field(min_length=1)
    ingredient_names: list[str] = Field(default_factory=list)
    dietary_tags: list[str] = Field(default_factory=list)
    allergen_tags: list[str] = Field(default_factory=list)
    contains_tags: list[str] = Field(default_factory=list)  # derived by the tagger from ingredient rules
    instructions: list[str] = Field(min_length=1)
    notes: str = ""
    tags: list[str] = Field(default_factory=list)


class StructuredQuery(BaseModel):
    """A parsed user query (SPECIFICATION.md FR-12 shape). Every filter field is a hard constraint (FR-8).

    `include_ingredients` lists ingredients the recipe must contain. `exclude_ingredients` lists
    ingredients, alias groups, or allergen/category names the recipe must not contain.
    Values are normalized by recipe_rag.query.filters.normalize_query before use.
    """

    text: str = ""
    include_ingredients: list[str] = Field(default_factory=list)
    exclude_ingredients: list[str] = Field(default_factory=list)
    dietary: list[str] = Field(default_factory=list)
    max_minutes: int | None = Field(default=None, ge=0)
    cuisine: list[str] = Field(default_factory=list)
    meal_type: str | None = None
