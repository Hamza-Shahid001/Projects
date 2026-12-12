"""Filter chips (SPECIFICATION.md FR-14): the parsed filters the user can see, remove, and confirm.

This is the state behind the UI. The Streamlit page (FR-19) renders these chips and calls these functions.
A removed chip drops only that one constraint. The user's confirmed query is what retrieval runs on.
"""

from __future__ import annotations

from dataclasses import dataclass

from recipe_rag.models import ALLOWED_DIETARY, ALLOWED_MEAL_TYPES, StructuredQuery
from recipe_rag.query.filters import normalize_query
from recipe_rag.retrieval.hybrid import drop_constraint, relaxed_variants


@dataclass(frozen=True)
class FilterChip:
    key: str   # identifies the constraint; pass to remove_chip (same label as hybrid.relaxed_variants)
    text: str  # what the user sees, e.g. "vegan", "≤20 min"


def _display(key: str) -> str:
    kind, _, value = key.partition(": ")
    if kind == "max time":
        return "≤" + value  # value is already "20 min"
    if kind == "include":
        return "with " + value
    if kind == "exclude":
        return "no " + value
    return value  # dietary, cuisine and meal type show just the value


def filter_chips(query: StructuredQuery) -> list[FilterChip]:
    """One chip per active hard constraint, in the same order as the constraint list."""
    normalized = normalize_query(query)
    return [FilterChip(key=label, text=_display(label)) for label, _ in relaxed_variants(normalized)]


def remove_chip(query: StructuredQuery, key: str) -> StructuredQuery:
    """The query without the constraint behind this chip. Other constraints and the free text are kept."""
    return drop_constraint(query, key)


ADDABLE_KINDS = ("include", "exclude", "dietary", "max_minutes", "cuisine", "meal_type")


def add_filter(query: StructuredQuery, kind: str, value: str | int) -> StructuredQuery:
    """User override (FR-14): add one filter. Values are checked against the same vocabularies as the parser.

    kind is one of ADDABLE_KINDS. Raises ValueError for an unknown kind or a value outside the vocabulary.
    """
    if kind == "include":
        return query.model_copy(update={"include_ingredients": [*query.include_ingredients, str(value)]})
    if kind == "exclude":
        return query.model_copy(update={"exclude_ingredients": [*query.exclude_ingredients, str(value)]})
    if kind == "dietary":
        if value not in ALLOWED_DIETARY:
            raise ValueError(f"unsupported dietary value: {value}")
        return query.model_copy(update={"dietary": [*query.dietary, str(value)]})
    if kind == "max_minutes":
        minutes = int(value)
        if minutes < 0:
            raise ValueError("max_minutes cannot be negative")
        return query.model_copy(update={"max_minutes": minutes})
    if kind == "cuisine":
        return query.model_copy(update={"cuisine": [*query.cuisine, str(value).strip().lower()]})
    if kind == "meal_type":
        if value not in ALLOWED_MEAL_TYPES:
            raise ValueError(f"unsupported meal_type: {value}")
        return query.model_copy(update={"meal_type": str(value)})
    raise ValueError(f"unknown filter kind: {kind}. Expected one of {', '.join(ADDABLE_KINDS)}")


def filters_applied_line(query: StructuredQuery) -> str:
    """Summary line for the UI, e.g. 'Filters applied: vegan, ≤20 min'. Empty when there are no filters."""
    chips = filter_chips(query)
    if not chips:
        return ""
    return "Filters applied: " + ", ".join(chip.text for chip in chips)
