"""Hybrid retrieval (SPECIFICATION.md 7.2, FR-7, FR-10, FR-11).

Steps:
  1. Hard filters in SQLite give the candidate IDs C. No candidates means an explicit "no match" (FR-11).
  2. Semantic search ranks C by cosine similarity to the query text.
  3. Optional BM25 ranks C by keyword match.
  4. Reciprocal rank fusion merges the rankings: score = sum over lists of 1 / (rrf_k + rank).
  5. The top-k recipes are returned with their matched filters and missing optional ingredients.

Constraints are never relaxed here. A recipe outside C can never be returned, whatever its score.
"""

from __future__ import annotations

import sqlite3
from collections import defaultdict
from collections.abc import Callable, Sequence
from contextlib import closing
from dataclasses import dataclass, field

from recipe_rag.config import load_settings
from recipe_rag.ingest.indexer import IndexStore
from recipe_rag.models import StructuredQuery
from recipe_rag.query.filters import candidate_ids, describe_constraints, expand_exclusions, load_rows, normalize_query
from recipe_rag.retrieval.keyword import rank_by_bm25
from recipe_rag.retrieval.vector import rank_by_similarity

EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass
class Hit:
    recipe_id: str
    title: str
    score: float  # fused (RRF) score; higher is better
    semantic_score: float | None  # cosine similarity, None when the query has no text
    keyword_score: float | None  # BM25 score, None when BM25 is off or no term matched
    source_file: str
    total_minutes: int | None
    matched_filters: list[str] = field(default_factory=list)
    missing_optional_ingredients: list[str] = field(default_factory=list)
    document: str = ""  # the indexed text (title, ingredients, steps), used as answer context (FR-15)


@dataclass
class Relaxation:
    constraint: str  # the single constraint that would be dropped, e.g. "dietary: vegan"
    candidates: int  # recipes that would pass every other hard filter


@dataclass
class RetrievalResult:
    hits: list[Hit]
    candidates: int  # recipes that passed every hard filter
    no_match: bool  # True when no recipe passed the hard filters (FR-11)
    constraints: list[str]
    relaxations: list[Relaxation] = field(default_factory=list)  # offered only on no match; never applied


def relaxed_variants(query: StructuredQuery) -> list[tuple[str, StructuredQuery]]:
    """Each active constraint paired with the query that drops only that constraint (FR-11).

    The labels match the wording of describe_constraints, one entry per named ingredient or value.
    """
    variants: list[tuple[str, StructuredQuery]] = []
    for name in query.include_ingredients:
        rest = [x for x in query.include_ingredients if x != name]
        variants.append((f"include: {name}", query.model_copy(update={"include_ingredients": rest})))
    for name in query.exclude_ingredients:
        rest = [x for x in query.exclude_ingredients if x != name]
        variants.append((f"exclude: {name}", query.model_copy(update={"exclude_ingredients": rest})))
    for value in query.dietary:
        rest = [x for x in query.dietary if x != value]
        variants.append((f"dietary: {value}", query.model_copy(update={"dietary": rest})))
    if query.max_minutes is not None:
        variants.append((f"max time: {query.max_minutes} min", query.model_copy(update={"max_minutes": None})))
    for value in query.cuisine:
        rest = [x for x in query.cuisine if x != value]
        variants.append((f"cuisine: {value}", query.model_copy(update={"cuisine": rest})))
    if query.meal_type:
        variants.append((f"meal type: {query.meal_type}", query.model_copy(update={"meal_type": None})))
    return variants


def drop_constraint(query: StructuredQuery, label: str) -> StructuredQuery:
    """Return the query without the named constraint. Call only when the user has asked for it (FR-11).

    `label` must be one of the labels from relaxed_variants(normalized query). Raises ValueError otherwise.
    """
    normalized = normalize_query(query)
    for variant_label, variant in relaxed_variants(normalized):
        if variant_label == label:
            return variant
    known = [name for name, _ in relaxed_variants(normalized)]
    raise ValueError(f"No active constraint named {label!r}. Active constraints: {known}")


def no_match_message(result: RetrievalResult) -> str:
    """Explicit user-facing statement for a no-match result (FR-11). Says nothing was relaxed."""
    if not result.no_match:
        raise ValueError("no_match_message is only meaningful for a no-match result")
    if not result.constraints:
        return "No recipes are in the collection to search. Run: python -m recipe_rag.ingest"
    lines = ["No recipe matches all of these constraints: " + "; ".join(result.constraints) + ".",
             "Nothing was returned, and no constraint was relaxed."]
    if result.relaxations:
        lines.append("If you want to relax one, name it. Dropping it would give:")
        lines.extend(f"  - {r.constraint}: {r.candidates} recipe(s)" for r in result.relaxations)
    return "\n".join(lines)


def rrf_merge(rankings: Sequence[Sequence[str]], k: int) -> dict[str, float]:
    """Reciprocal rank fusion: score = sum of 1 / (k + rank) over each ranking. Ranks start at 1."""
    scores: dict[str, float] = defaultdict(float)
    for ranking in rankings:
        for rank, recipe_id in enumerate(ranking, start=1):
            scores[recipe_id] += 1.0 / (k + rank)
    return dict(scores)


def retrieve(
    store: IndexStore,
    query: StructuredQuery,
    embed: EmbedFn,
    *,
    top_k: int | None = None,
    candidate_pool: int | None = None,
    use_bm25: bool | None = None,
    rrf_k: int | None = None,
) -> RetrievalResult:
    """Run hybrid retrieval. Keyword arguments override config/settings.yaml (retrieval section)."""
    settings = load_settings()["retrieval"]
    top_k = settings["top_k"] if top_k is None else top_k
    candidate_pool = settings["candidate_pool"] if candidate_pool is None else candidate_pool
    use_bm25 = settings["use_bm25"] if use_bm25 is None else use_bm25
    rrf_k = settings["rrf_k"] if rrf_k is None else rrf_k

    query = normalize_query(query)
    constraints = describe_constraints(query)
    excluded_names = expand_exclusions(query.exclude_ingredients)

    if not store.exists():
        raise RuntimeError("No index yet. Run: python -m recipe_rag.ingest")
    with closing(sqlite3.connect(store.sqlite_path)) as conn:
        ids = candidate_ids(conn, query, excluded_names)
        if not ids:
            # Counts only, so the user can choose what to relax. Nothing is returned from these queries.
            relaxations = [
                Relaxation(constraint=label, candidates=len(candidate_ids(
                    conn, variant, expand_exclusions(variant.exclude_ingredients))))
                for label, variant in relaxed_variants(query)
            ]
            return RetrievalResult(hits=[], candidates=0, no_match=True, constraints=constraints,
                                   relaxations=relaxations)
        rows = load_rows(conn, ids)

    stored = store.fetch_vectors(ids)
    missing = [rid for rid in ids if rid not in stored]
    if missing:
        raise RuntimeError(
            f"Index is out of sync: {len(missing)} recipe(s) have no vector. Run: python -m recipe_rag.ingest"
        )
    vectors = {rid: vector for rid, (vector, _) in stored.items()}
    documents = {rid: document for rid, (_, document) in stored.items()}

    rankings: list[list[str]] = []
    semantic: dict[str, float] = {}
    keyword: dict[str, float] = {}
    if query.text:
        query_vector = embed([query.text])[0]
        ranked = rank_by_similarity(vectors, query_vector)
        semantic = dict(ranked)
        rankings.append([rid for rid, _ in ranked[:candidate_pool]])
        if use_bm25:
            keyword_ranked = rank_by_bm25(documents, query.text)
            keyword = dict(keyword_ranked)
            rankings.append([rid for rid, _ in keyword_ranked[:candidate_pool]])

    fused = rrf_merge(rankings, rrf_k)
    order = sorted(ids, key=lambda rid: (-fused.get(rid, 0.0), -semantic.get(rid, 0.0), rid))

    include = set(query.include_ingredients)
    hits: list[Hit] = []
    for rid in order[:top_k]:
        row = rows[rid]
        optional_missing = [name for name, optional in row["ingredients"] if optional and name not in include]
        hits.append(Hit(
            recipe_id=rid,
            title=row["title"],
            score=fused.get(rid, 0.0),
            semantic_score=semantic.get(rid),
            keyword_score=keyword.get(rid),
            source_file=row["source_file"],
            total_minutes=row["total_minutes"],
            matched_filters=list(constraints),
            missing_optional_ingredients=list(dict.fromkeys(optional_missing)),
            document=documents[rid],
        ))
    return RetrievalResult(hits=hits, candidates=len(ids), no_match=False, constraints=constraints)
