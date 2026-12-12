"""Plain helpers for the Streamlit page (FR-19). No Streamlit imports here, so these are unit-tested directly.

Two sources of filters feed one search:
  - parsed filters from the request (FR-12/13), shown as removable chips (FR-14);
  - the user's sidebar choices (FR-19).
merge_filters combines them. Sidebar choices add to the parsed filters; a time limit keeps the tighter of the two.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable
from contextlib import closing
from pathlib import Path

from recipe_rag.models import StructuredQuery
from recipe_rag.query.filters import load_rows


def _union(first: Iterable[str], second: Iterable[str]) -> list[str]:
    return list(dict.fromkeys([*first, *second]))


def merge_filters(parsed: StructuredQuery, user: StructuredQuery) -> StructuredQuery:
    """Parsed request filters plus the sidebar choices. Every merged field stays a hard constraint (FR-8)."""
    times = [m for m in (parsed.max_minutes, user.max_minutes) if m is not None]
    return StructuredQuery(
        text=parsed.text or user.text,
        include_ingredients=_union(parsed.include_ingredients, user.include_ingredients),
        exclude_ingredients=_union(parsed.exclude_ingredients, user.exclude_ingredients),
        dietary=_union(parsed.dietary, user.dietary),
        max_minutes=min(times) if times else None,
        cuisine=_union(parsed.cuisine, user.cuisine),
        meal_type=user.meal_type or parsed.meal_type,
    )


def parse_list(text: str) -> list[str]:
    """'chicken, lemon ,  ' -> ['chicken', 'lemon']."""
    return [part.strip() for part in text.split(",") if part.strip()]


def cuisine_options(sqlite_path: Path) -> list[str]:
    """Cuisines present in the index, for the dropdown. Empty when there is no index yet."""
    if not sqlite_path.exists():
        return []
    with closing(sqlite3.connect(sqlite_path)) as conn:
        rows = conn.execute(
            "SELECT DISTINCT cuisine FROM recipes WHERE cuisine IS NOT NULL ORDER BY cuisine"
        ).fetchall()
    return [row[0] for row in rows]


def ingredients_by_id(sqlite_path: Path, recipe_ids: Iterable[str]) -> dict[str, list[str]]:
    """Ingredient names for the given recipes, for the recipe cards and the verifier (FR-17)."""
    ids = list(recipe_ids)
    if not ids or not sqlite_path.exists():
        return {}
    with closing(sqlite3.connect(sqlite_path)) as conn:
        rows = load_rows(conn, ids)
    return {rid: [name for name, _ in row["ingredients"]] for rid, row in rows.items()}
