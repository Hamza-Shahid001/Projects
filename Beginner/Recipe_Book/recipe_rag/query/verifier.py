"""Constraint verifier (SPECIFICATION.md FR-17, section 7.3): the answer must never include an excluded ingredient.

Two checks run after the model answers:
  1. Text: the answer names an excluded ingredient, or one of its alias-group members, anywhere in its text.
     Terms followed by "-free" ("dairy-free") are not counted, since they say the dish avoids the ingredient.
  2. Recipes: a recipe mentioned in the answer (its ID is cited) has an excluded ingredient in its own list.
     Hits are already filtered (FR-8), so this should not happen. If it does, the index or the filter is wrong.

A violation is never passed silently. `with_violation_warning` adds a visible warning to the answer (section 7.3).
This module does not regenerate the answer.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Mapping
from dataclasses import dataclass, field

from recipe_rag.query.citations import CITED_ID

VIOLATION_WARNING = (
    "Warning: this answer may include an ingredient you asked to avoid ({items}). "
    "Check the recipe ingredients before you cook."
)


@dataclass
class VerifyReport:
    ok: bool
    violations: list[str] = field(default_factory=list)  # ingredient names that were found
    problems: list[str] = field(default_factory=list)  # human-readable reasons


def _mention_pattern(term: str) -> re.Pattern[str]:
    # Whole word, optional plural (-s / -es), and not followed by "-free".
    escaped = re.escape(term.lower())
    return re.compile(rf"(?<![\w-]){escaped}(?:es|s)?(?![\w])(?!-free\b)", re.IGNORECASE)


def verify_answer(
    answer: str,
    excluded: Iterable[str],
    recipe_ingredients: Mapping[str, Iterable[str]] | None = None,
) -> VerifyReport:
    """Check an answer against the excluded ingredient names.

    `excluded` is the expanded set from filters.expand_exclusions (terms plus alias members).
    `recipe_ingredients` maps recipe ID to its ingredient names; it is used for the recipes the answer cites.
    """
    names = sorted({name.strip().lower() for name in excluded if name.strip()})
    violations: list[str] = []
    problems: list[str] = []

    for name in names:
        if _mention_pattern(name).search(answer):
            violations.append(name)
            problems.append(f"answer mentions excluded ingredient '{name}'")

    if recipe_ingredients:
        cited = {match.group(0) for match in CITED_ID.finditer(answer)}
        for rid in sorted(cited & set(recipe_ingredients)):
            listed = {ing.strip().lower() for ing in recipe_ingredients[rid]}
            for name in names:
                if name in listed:
                    if name not in violations:
                        violations.append(name)
                    problems.append(f"recipe {rid} lists excluded ingredient '{name}'")

    return VerifyReport(ok=not problems, violations=violations, problems=problems)


def with_violation_warning(answer: str, report: VerifyReport) -> str:
    """The answer unchanged when it passed. Otherwise the answer with a visible warning appended."""
    if report.ok:
        return answer
    items = ", ".join(report.violations)
    return f"{answer}\n\n{VIOLATION_WARNING.format(items=items)}"
