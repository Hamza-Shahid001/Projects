"""Ingestion pipeline (section 6.2): load -> validate -> normalize -> tag -> hash -> embed -> store.

Idempotent (FR-3): each recipe's content hash is compared with the stored hash. Only new or
changed recipes are embedded and written. Recipes whose files are gone are deleted from the index.
"""

from __future__ import annotations

import hashlib
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from recipe_rag.config import ROOT
from recipe_rag.ingest.indexer import IndexStore
from recipe_rag.ingest.loaders import find_source_files, load_source_file
from recipe_rag.ingest.normalize import normalize_recipe
from recipe_rag.ingest.tagger import IngredientRule, apply_rules, load_rules
from recipe_rag.models import Recipe

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass
class IngestReport:
    files_scanned: int = 0
    added: list[str] = field(default_factory=list)
    updated: list[str] = field(default_factory=list)
    unchanged: list[str] = field(default_factory=list)
    removed: list[str] = field(default_factory=list)
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (where, reason)
    tag_notes: list[str] = field(default_factory=list)


def make_sentence_transformer_embedder(model_name: str) -> EmbedFn:
    """Local embeddings (section 6.3). The model loads on the first call, so a no-op run stays fast."""
    state: dict[str, Any] = {}

    def embed(texts: list[str]) -> list[list[float]]:
        if "model" not in state:
            from sentence_transformers import SentenceTransformer  # slow import, so done lazily

            state["model"] = SentenceTransformer(model_name)
        vectors = state["model"].encode(texts, normalize_embeddings=True, show_progress_bar=False)
        return [list(map(float, row)) for row in vectors]

    return embed


def embedding_text(recipe: Recipe) -> str:
    names = ", ".join(recipe.ingredient_names)
    steps = " ".join(recipe.instructions)
    return f"{recipe.title}. Cuisine: {recipe.cuisine or 'unknown'}. Meal: {recipe.meal_type or 'unknown'}. Ingredients: {names}. Steps: {steps}"


def build_recipe(raw: dict[str, Any], source_file: str, rules: dict[str, IngredientRule]) -> tuple[Recipe, list[str]]:
    """Validate, normalize, and tag one raw record. Returns the recipe and the dietary tags removed by rules.

    The content hash covers the final normalized recipe, so a change to a rule or synonym also
    re-indexes the recipes it affects.
    """
    recipe = normalize_recipe(Recipe.model_validate(raw))
    result = apply_rules(recipe, rules)
    recipe = result.recipe.model_copy(update={"source_file": source_file})
    digest = hashlib.sha256(recipe.model_dump_json().encode("utf-8")).hexdigest()
    return recipe.model_copy(update={"content_hash": f"sha256:{digest}"}), result.removed_dietary


def describe_error(exc: Exception) -> str:
    if isinstance(exc, ValidationError):
        parts = [f"{'.'.join(str(p) for p in err['loc']) or 'record'}: {err['msg']}" for err in exc.errors()]
        return "; ".join(parts)
    return str(exc)


def _display_path(path: Path) -> str:
    try:
        return path.resolve().relative_to(ROOT).as_posix()
    except ValueError:
        return path.as_posix()


def run_ingest(source_dir: Path, store: IndexStore, embed: EmbedFn, *, rebuild: bool = False) -> IngestReport:
    report = IngestReport()
    if rebuild:
        store.reset()
    store.init()
    rules = load_rules()

    recipes: dict[str, Recipe] = {}
    for path in find_source_files(source_dir):
        report.files_scanned += 1
        display = _display_path(path)
        result = load_source_file(path, display)
        if result.error:
            report.skipped.append((display, result.error))
            continue
        for number, raw in enumerate(result.records, start=1):
            where = display if len(result.records) == 1 else f"{display} (record {number})"
            try:
                recipe, removed = build_recipe(raw, display, rules)
            except (ValidationError, ValueError) as exc:
                report.skipped.append((where, describe_error(exc)))
                continue
            if recipe.id in recipes:
                report.skipped.append((where, f"duplicate id {recipe.id} (first seen in {recipes[recipe.id].source_file})"))
                continue
            recipes[recipe.id] = recipe
            if removed:
                report.tag_notes.append(f"{recipe.id}: removed dietary tag(s) {', '.join(removed)} (an ingredient contradicts them)")

    existing = store.existing_hashes()
    to_write: list[Recipe] = []
    for recipe_id, recipe in recipes.items():
        previous = existing.get(recipe_id)
        if previous is None:
            report.added.append(recipe_id)
            to_write.append(recipe)
        elif previous != recipe.content_hash:
            report.updated.append(recipe_id)
            to_write.append(recipe)
        else:
            report.unchanged.append(recipe_id)

    report.removed = sorted(set(existing) - set(recipes))
    store.delete(report.removed)

    if to_write:
        texts = [embedding_text(recipe) for recipe in to_write]
        vectors = embed(texts)
        if len(vectors) != len(to_write):
            raise RuntimeError("embedder returned a different number of vectors than texts")
        for recipe, vector, text in zip(to_write, vectors, texts):
            store.upsert(recipe, vector, text)
    return report
