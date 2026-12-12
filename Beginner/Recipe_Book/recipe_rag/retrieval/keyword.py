"""Keyword (BM25) ranking over candidate recipes (FR-7 step 3, optional). Helps exact ingredient names."""

from __future__ import annotations

import re
from collections.abc import Mapping

from rank_bm25 import BM25Okapi

_WORD = re.compile(r"[a-z0-9]+")


def tokenize(text: str) -> list[str]:
    return _WORD.findall(text.lower())


def rank_by_bm25(documents: Mapping[str, str], query_text: str) -> list[tuple[str, float]]:
    """(recipe_id, BM25 score) pairs for recipes with at least one matching term, best first."""
    if not documents or not tokenize(query_text):
        return []
    ids = sorted(documents)
    index = BM25Okapi([tokenize(documents[rid]) for rid in ids])
    scores = index.get_scores(tokenize(query_text))
    ranked = sorted(zip(ids, scores), key=lambda pair: (-pair[1], pair[0]))
    return [(rid, float(score)) for rid, score in ranked if score > 0]
