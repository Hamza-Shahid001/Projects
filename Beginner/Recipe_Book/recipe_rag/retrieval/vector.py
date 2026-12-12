"""Semantic ranking over candidate recipes (FR-7 step 2). Cosine similarity on stored vectors."""

from __future__ import annotations

from collections.abc import Mapping, Sequence

import numpy as np


def rank_by_similarity(
    vectors: Mapping[str, Sequence[float]], query_vector: Sequence[float]
) -> list[tuple[str, float]]:
    """(recipe_id, cosine similarity) pairs, best first. Ties are broken by recipe ID for determinism."""
    if not vectors:
        return []
    ids = sorted(vectors)
    matrix = np.asarray([vectors[rid] for rid in ids], dtype=np.float64)
    query = np.asarray(query_vector, dtype=np.float64)
    norms = np.linalg.norm(matrix, axis=1) * (np.linalg.norm(query) or 1.0)
    norms[norms == 0] = 1.0  # a zero vector scores 0 instead of dividing by zero
    scores = (matrix @ query) / norms
    ranked = sorted(zip(ids, scores.tolist()), key=lambda pair: (-pair[1], pair[0]))
    return [(rid, float(score)) for rid, score in ranked]
