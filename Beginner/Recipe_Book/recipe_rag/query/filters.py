"""Hard filters (SPECIFICATION.md 7.1, FR-8, FR-9), run in SQLite before any semantic search.

Rules:
  * Every active constraint must hold. A recipe that fails one is never returned.
  * Missing data fails closed: a recipe without a total time is excluded by a max-time filter.
  * Ingredient matching uses normalized names only, never raw text.
"""

from __future__ import annotations

import sqlite3
from collections.abc import Iterable, Sequence
from functools import lru_cache

from recipe_rag.config import load_yaml
from recipe_rag.ingest.normalize import clean, normalize_name
from recipe_rag.models import ALLOWED_DIETARY, ALLOWED_MEAL_TYPES, StructuredQuery

# Tag kinds that an exclusion term may match directly, for example "tree-nut" or "dairy".
EXCLUDABLE_TAG_KINDS = ("allergen", "contains")
_CHUNK = 500  # keeps SQLite parameter lists small


def _unique(values: Iterable[str]) -> list[str]:
    return list(dict.fromkeys(value for value in values if value))


def _marks(count: int) -> str:
    return ",".join("?" * count)


def normalize_query(query: StructuredQuery) -> StructuredQuery:
    """Normalize names and check vocabularies. Raises ValueError for unknown diets or meal types."""
    dietary = _unique(clean(value) for value in query.dietary)
    unknown_diets = [value for value in dietary if value not in ALLOWED_DIETARY]
    if unknown_diets:
        raise ValueError(f"unknown dietary filter: {', '.join(unknown_diets)}")

    meal_type = clean(query.meal_type) if query.meal_type else None
    if meal_type and meal_type not in ALLOWED_MEAL_TYPES:
        raise ValueError(f"unknown meal_type filter: {query.meal_type}")

    return StructuredQuery(
        text=query.text.strip(),
        include_ingredients=_unique(normalize_name(value) for value in query.include_ingredients),
        exclude_ingredients=_unique(normalize_name(value) for value in query.exclude_ingredients),
        dietary=dietary,
        max_minutes=query.max_minutes,
        cuisine=_unique(clean(value) for value in query.cuisine),
        meal_type=meal_type or None,
    )


def parse_exclusion_groups(raw: dict) -> dict[str, frozenset[str]]:
    """Alias group name -> member ingredient names. Raises ValueError for a malformed group.

    A member list must be a YAML list of strings. A bare string would otherwise be iterated
    character by character (`dairy: milk` would exclude "m", "i", "l", "k"), so it is rejected.
    """
    groups: dict[str, frozenset[str]] = {}
    for group, members in raw.items():
        if not isinstance(members, list) or not all(isinstance(m, str) for m in members):
            raise ValueError(f"exclusion group {group!r} must be a list of ingredient names")
        groups[normalize_name(str(group))] = frozenset(normalize_name(m) for m in members)
    return groups


@lru_cache(maxsize=1)
def exclusion_groups() -> dict[str, frozenset[str]]:
    """Alias group name -> member ingredient names, from config/exclusion_aliases.yaml (FR-9)."""
    return parse_exclusion_groups(load_yaml("exclusion_aliases.yaml"))


def expand_exclusions(terms: Iterable[str]) -> frozenset[str]:
    """Ingredient names to exclude: each term plus the members of its alias group, if it has one."""
    groups = exclusion_groups()
    names: set[str] = set()
    for term in terms:
        names.add(term)
        names |= groups.get(term, frozenset())
    return frozenset(names)


def describe_constraints(query: StructuredQuery) -> list[str]:
    """Human-readable list of the active constraints, for display and for 'no match' messages."""
    parts: list[str] = []
    if query.include_ingredients:
        parts.append("include: " + ", ".join(query.include_ingredients))
    if query.exclude_ingredients:
        parts.append("exclude: " + ", ".join(query.exclude_ingredients))
    if query.dietary:
        parts.append("dietary: " + ", ".join(query.dietary))
    if query.max_minutes is not None:
        parts.append(f"max time: {query.max_minutes} min")
    if query.cuisine:
        parts.append("cuisine: " + ", ".join(query.cuisine))
    if query.meal_type:
        parts.append(f"meal type: {query.meal_type}")
    return parts


def candidate_ids(conn: sqlite3.Connection, query: StructuredQuery, excluded_names: frozenset[str]) -> list[str]:
    """IDs of recipes that pass every hard filter. `query` must already be normalized."""
    clauses: list[str] = []
    params: list[object] = []

    if query.max_minutes is not None:
        clauses.append("r.total_minutes IS NOT NULL AND r.total_minutes <= ?")
        params.append(query.max_minutes)
    if query.cuisine:
        clauses.append(f"r.cuisine IN ({_marks(len(query.cuisine))})")
        params.extend(query.cuisine)
    if query.meal_type:
        clauses.append("r.meal_type = ?")
        params.append(query.meal_type)
    for diet in query.dietary:
        clauses.append("EXISTS (SELECT 1 FROM tags t WHERE t.recipe_id = r.id AND t.kind = 'dietary' AND t.value = ?)")
        params.append(diet)
    for name in query.include_ingredients:
        clauses.append("EXISTS (SELECT 1 FROM ingredients g WHERE g.recipe_id = r.id AND g.name = ?)")
        params.append(name)
    if excluded_names:
        ordered = sorted(excluded_names)
        clauses.append(f"NOT EXISTS (SELECT 1 FROM ingredients g WHERE g.recipe_id = r.id AND g.name IN ({_marks(len(ordered))}))")
        params.extend(ordered)
    if query.exclude_ingredients:
        terms = query.exclude_ingredients
        clauses.append(
            "NOT EXISTS (SELECT 1 FROM tags t WHERE t.recipe_id = r.id "
            f"AND t.kind IN ({_marks(len(EXCLUDABLE_TAG_KINDS))}) AND t.value IN ({_marks(len(terms))}))"
        )
        params.extend(EXCLUDABLE_TAG_KINDS)
        params.extend(terms)

    sql = "SELECT r.id FROM recipes r"
    if clauses:
        sql += " WHERE " + " AND ".join(clauses)
    sql += " ORDER BY r.id"
    return [row[0] for row in conn.execute(sql, params)]


def load_rows(conn: sqlite3.Connection, ids: Sequence[str]) -> dict[str, dict]:
    """Display fields and ingredient lists for the given recipe IDs."""
    rows: dict[str, dict] = {}
    for start in range(0, len(ids), _CHUNK):
        chunk = list(ids[start:start + _CHUNK])
        for rid, title, source, minutes in conn.execute(
            f"SELECT id, title, source_file, total_minutes FROM recipes WHERE id IN ({_marks(len(chunk))})", chunk
        ):
            rows[rid] = {"title": title, "source_file": source, "total_minutes": minutes, "ingredients": []}
        for rid, name, optional in conn.execute(
            "SELECT recipe_id, name, optional FROM ingredients WHERE recipe_id IN "
            f"({_marks(len(chunk))}) ORDER BY recipe_id, position", chunk
        ):
            rows[rid]["ingredients"].append((name, bool(optional)))
    return rows
