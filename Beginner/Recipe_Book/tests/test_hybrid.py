"""Hybrid retrieval tests (FR-7, FR-10, FR-11)."""

import pytest

from recipe_rag.ingest.pipeline import embedding_text
from recipe_rag.models import StructuredQuery
from recipe_rag.query.filters import expand_exclusions, normalize_query
from recipe_rag.retrieval.hybrid import drop_constraint, no_match_message, retrieve, rrf_merge
from recipe_rag.retrieval.keyword import rank_by_bm25
from recipe_rag.retrieval.vector import rank_by_similarity
from tests.conftest import fake_embed
from tests.test_filters import reference_match


def run(store, **kwargs):
    query = kwargs.pop("query")
    return retrieve(store, query, fake_embed, **kwargs)


def reference_ids(recipes, query):
    normalized = normalize_query(query)
    return {rid for rid, recipe in recipes.items() if reference_match(recipe, normalized)}


# ----- retrieval end to end on the sample index -------------------------------------------

def test_no_match_is_reported_explicitly_and_not_relaxed(sample_index):
    result = run(sample_index, query=StructuredQuery(text="soup", include_ingredients=["unobtainium"]))
    assert result.no_match is True
    assert result.hits == []
    assert result.candidates == 0
    assert "include: unobtainium" in result.constraints


def test_impossible_combination_is_a_no_match(sample_index):
    # Chicken is never vegan under the rules, so no recipe can satisfy both.
    result = run(sample_index, query=StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"]))
    assert result.no_match is True
    assert result.hits == []


def test_no_match_offers_relaxation_counts_without_applying_them(sample_index, sample_recipes):
    query = StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"])
    result = run(sample_index, query=query)
    assert result.no_match is True and result.hits == []  # counts are offered, nothing is returned

    labels = [r.constraint for r in result.relaxations]
    assert labels == ["include: chicken thigh", "dietary: vegan"]
    without_vegan = {rid for rid, r in sample_recipes.items()
                     if reference_match(r, normalize_query(StructuredQuery(include_ingredients=["chicken thigh"])))}
    by_label = {r.constraint: r.candidates for r in result.relaxations}
    assert by_label["dietary: vegan"] == len(without_vegan)


def test_no_match_message_says_nothing_was_relaxed(sample_index):
    result = run(sample_index, query=StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"]))
    message = no_match_message(result)
    assert "No recipe matches all of these constraints" in message
    assert "include: chicken thigh" in message and "dietary: vegan" in message
    assert "no constraint was relaxed" in message
    assert "dietary: vegan: " in message


def test_drop_constraint_removes_only_the_named_constraint(sample_index):
    query = StructuredQuery(include_ingredients=["chicken thigh"], dietary=["vegan"], max_minutes=60)
    relaxed = drop_constraint(query, "dietary: vegan")
    assert relaxed.dietary == []
    assert relaxed.include_ingredients == ["chicken thigh"]
    assert relaxed.max_minutes == 60
    assert query.dietary == ["vegan"]  # the original query is untouched

    result = run(sample_index, query=relaxed)
    assert result.no_match is False and result.hits


def test_drop_constraint_rejects_unknown_label():
    with pytest.raises(ValueError, match="No active constraint named"):
        drop_constraint(StructuredQuery(dietary=["vegan"]), "dietary: halal")


def test_every_hit_satisfies_the_hard_filters(sample_index, sample_recipes):
    query = StructuredQuery(text="quick dinner", dietary=["vegetarian"], exclude_ingredients=["dairy"], max_minutes=40)
    result = run(sample_index, query=query, top_k=20)
    assert not result.no_match
    allowed = reference_ids(sample_recipes, query)
    assert {hit.recipe_id for hit in result.hits} <= allowed
    assert result.candidates == len(allowed)


def test_top_k_limits_results_and_scores_are_ordered(sample_index):
    result = run(sample_index, query=StructuredQuery(text="lemon chicken rice"), top_k=3)
    assert len(result.hits) == 3
    scores = [hit.score for hit in result.hits]
    assert scores == sorted(scores, reverse=True)


def test_hits_carry_match_explanation_fields(sample_index):
    query = StructuredQuery(text="dinner", exclude_ingredients=["egg"], max_minutes=60)
    result = run(sample_index, query=query, top_k=5)
    assert result.hits
    for hit in result.hits:
        assert hit.title
        assert hit.source_file
        assert hit.matched_filters == result.constraints
        assert hit.semantic_score is not None  # the query has text
        assert hit.keyword_score is None  # BM25 is off by default in the test call below


def test_missing_optional_ingredients_are_optional_and_not_in_the_query(sample_index, sample_recipes):
    query = StructuredQuery(text="garnish", include_ingredients=["chickpea"])
    result = run(sample_index, query=query, top_k=20)
    for hit in result.hits:
        recipe = sample_recipes[hit.recipe_id]
        optional = {ing.name for ing in recipe.ingredients if ing.optional}
        assert set(hit.missing_optional_ingredients) <= optional
        assert "chickpea" not in hit.missing_optional_ingredients


def test_without_text_there_is_no_semantic_score(sample_index):
    result = run(sample_index, query=StructuredQuery(dietary=["vegan"]), top_k=5)
    assert result.hits
    assert all(hit.semantic_score is None for hit in result.hits)


def test_bm25_merge_adds_keyword_scores_when_enabled(sample_index):
    query = StructuredQuery(text="chickpea")
    result = run(sample_index, query=query, top_k=20, use_bm25=True)
    assert any(hit.keyword_score is not None for hit in result.hits)


def test_hard_filters_beat_semantic_score(sample_index, sample_recipes):
    """FR-8: a recipe that fails a filter is never returned, even when it is the best semantic match.

    The query is each recipe's exact embedding text, so that recipe scores the highest possible cosine
    similarity (1.0). Excluding one of its ingredients must still drop it from the results.
    """
    for rid, recipe in sample_recipes.items():
        text = embedding_text(recipe)
        baseline = run(sample_index, query=StructuredQuery(text=text), top_k=5)
        assert baseline.hits[0].recipe_id == rid, "the test only means something if the recipe ranks first"

        excluded_name = recipe.ingredient_names[0]
        filtered = run(sample_index, query=StructuredQuery(text=text, exclude_ingredients=[excluded_name]), top_k=20)
        returned = {hit.recipe_id for hit in filtered.hits}
        assert rid not in returned, f"{rid} contains {excluded_name} but was returned"
        for other in returned:
            assert excluded_name not in sample_recipes[other].ingredient_names


def test_exclusion_alias_is_honoured_end_to_end(sample_index, sample_recipes):
    query = StructuredQuery(text="breakfast", exclude_ingredients=["dairy"])
    result = run(sample_index, query=query, top_k=20)
    for hit in result.hits:
        assert not set(sample_recipes[hit.recipe_id].ingredient_names) & expand_exclusions(["dairy"])


# ----- building blocks ----------------------------------------------------------------------

def test_rrf_scores_documents_ranked_high_in_several_lists_higher():
    scores = rrf_merge([["a", "b", "c"], ["b", "a"]], k=60)
    assert scores["a"] == pytest.approx(1 / 61 + 1 / 62)
    assert scores["b"] == pytest.approx(1 / 62 + 1 / 61)
    assert scores["c"] == pytest.approx(1 / 63)
    assert scores["a"] > scores["c"]


def test_rrf_with_no_rankings_is_empty():
    assert rrf_merge([], k=60) == {}


def test_similarity_ranks_by_cosine_then_id():
    ranked = rank_by_similarity({"a": [1, 0], "b": [0, 1], "c": [1, 1]}, [1, 0])
    assert [rid for rid, _ in ranked] == ["a", "c", "b"]
    assert ranked[0][1] == pytest.approx(1.0)


def test_similarity_ignores_vector_length():
    ranked = rank_by_similarity({"short": [1, 0], "long": [10, 0]}, [1, 0])
    assert [score for _, score in ranked] == [pytest.approx(1.0), pytest.approx(1.0)]


def test_bm25_returns_only_documents_with_a_matching_term():
    # BM25 gives a term zero weight when it is in half of a two-document corpus, so use four documents.
    docs = {
        "a": "lemon garlic chicken",
        "b": "rice pudding",
        "c": "bread butter",
        "d": "beans tomato",
    }
    ranked = rank_by_bm25(docs, "lemon")
    assert [rid for rid, _ in ranked] == ["a"]
    assert ranked[0][1] > 0
