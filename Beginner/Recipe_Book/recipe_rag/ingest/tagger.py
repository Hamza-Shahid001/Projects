"""Tagger (FR-6): applies config/dietary_rules.yaml to a normalized recipe.

What the rules do:
  * not:       REMOVES a dietary tag the recipe declares but an ingredient contradicts.
  * allergens: ADDS allergen tags.
  * contains:  records ingredient categories (meat, dairy, ...) as derived "contains" tags.

Fail-safe rules:
  * A rule never adds a dietary tag. A recipe with no declared diet keeps none.
  * Explicit dietary tags survive unless a rule contradicts them. They can be stricter than the
    rules, never looser.
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import Any

from recipe_rag.config import load_yaml
from recipe_rag.ingest.normalize import normalize_name
from recipe_rag.models import ALLOWED_ALLERGENS, ALLOWED_CONTAINS, ALLOWED_DIETARY, Recipe

RULE_KEYS = frozenset({"contains", "not", "allergens"})


@dataclass(frozen=True)
class IngredientRule:
    not_diets: frozenset[str] = frozenset()
    allergens: frozenset[str] = frozenset()
    contains: frozenset[str] = frozenset()


@dataclass
class TagResult:
    recipe: Recipe
    removed_dietary: list[str] = field(default_factory=list)
    added_allergens: list[str] = field(default_factory=list)


def _checked_values(name: str, spec: Mapping[str, Any], key: str, allowed: frozenset[str]) -> frozenset[str]:
    values = spec.get(key) or []
    if not isinstance(values, list):
        raise ValueError(f"rule for {name!r}: {key} must be a list")
    unknown = [str(value) for value in values if str(value) not in allowed]
    if unknown:
        raise ValueError(f"rule for {name!r}: unknown {key} value(s): {', '.join(unknown)}")
    return frozenset(str(value) for value in values)


def rules_from_mapping(raw: Mapping[str, Any]) -> dict[str, IngredientRule]:
    """Build rules from the `ingredients` mapping of dietary_rules.yaml. Raises ValueError on bad input."""
    rules: dict[str, IngredientRule] = {}
    for name, spec in raw.items():
        spec = spec or {}
        if not isinstance(spec, Mapping):
            raise ValueError(f"rule for {name!r} must be a mapping")
        unknown_keys = set(spec) - RULE_KEYS
        if unknown_keys:
            raise ValueError(f"rule for {name!r} has unknown key(s): {', '.join(sorted(map(str, unknown_keys)))}")
        rules[normalize_name(str(name))] = IngredientRule(
            not_diets=_checked_values(name, spec, "not", ALLOWED_DIETARY),
            allergens=_checked_values(name, spec, "allergens", ALLOWED_ALLERGENS),
            contains=_checked_values(name, spec, "contains", ALLOWED_CONTAINS),
        )
    return rules


def load_rules() -> dict[str, IngredientRule]:
    return rules_from_mapping(load_yaml("dietary_rules.yaml").get("ingredients") or {})


def apply_rules(recipe: Recipe, rules: Mapping[str, IngredientRule]) -> TagResult:
    not_diets: set[str] = set()
    allergens: set[str] = set()
    contains: set[str] = set()
    for name in recipe.ingredient_names:  # optional ingredients count too (fail closed)
        rule = rules.get(name)
        if rule:
            not_diets |= rule.not_diets
            allergens |= rule.allergens
            contains |= rule.contains

    kept = [tag for tag in recipe.dietary_tags if tag not in not_diets]
    removed = [tag for tag in recipe.dietary_tags if tag in not_diets]
    new_allergens = sorted(allergens - set(recipe.allergen_tags))
    updated = recipe.model_copy(update={
        "dietary_tags": kept,
        "allergen_tags": sorted(set(recipe.allergen_tags) | allergens),
        "contains_tags": sorted(contains),  # derived only; any value in the source file is replaced
    })
    return TagResult(recipe=updated, removed_dietary=removed, added_allergens=new_allergens)
