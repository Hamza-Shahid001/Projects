"""Grounded answer tests (FR-15). Real retrieval on the sample index; the LLM is a fake."""

from recipe_rag.models import StructuredQuery
from recipe_rag.query.answer import NOT_IN_COLLECTION, NO_HITS_ANSWER, SYSTEM_PROMPT, answer_prompt, build_context, generate_answer
from recipe_rag.retrieval.hybrid import retrieve
from tests.conftest import fake_embed


class RecordingLLM:
    def __init__(self, reply: str = "  Answer [rcp_x].  "):
        self.reply = reply
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return self.reply


def top_hits(sample_index, text="lemon chicken rice", k=2):
    return retrieve(sample_index, StructuredQuery(text=text), fake_embed, top_k=k).hits


def test_hits_carry_the_indexed_document_text(sample_index):
    hits = top_hits(sample_index)
    assert hits and all(hit.document for hit in hits)
    assert "Steps:" in hits[0].document and "Ingredients:" in hits[0].document


def test_context_has_one_numbered_block_per_hit_with_its_id(sample_index):
    hits = top_hits(sample_index, k=3)
    context = build_context(hits)
    for number, hit in enumerate(hits, start=1):
        assert f"[Recipe {number}] ID: {hit.recipe_id}" in context
        assert hit.title in context


def test_only_retrieved_recipes_appear_in_the_prompt(sample_index, sample_recipes):
    hits = top_hits(sample_index, k=2)
    prompt = answer_prompt("what is in the first one?", hits)
    kept = {hit.recipe_id for hit in hits}
    for rid in sample_recipes:
        if rid not in kept:
            assert rid not in prompt, f"{rid} was not retrieved but reached the prompt"
    assert "what is in the first one?" in prompt


def test_system_prompt_forbids_outside_knowledge_and_names_the_refusal_phrase():
    assert "ONLY" in SYSTEM_PROMPT
    assert f'"{NOT_IN_COLLECTION}"' in SYSTEM_PROMPT
    assert "cite" in SYSTEM_PROMPT.lower()


def test_generation_sends_the_system_prompt_and_context_and_returns_the_reply(sample_index):
    hits = top_hits(sample_index)
    llm = RecordingLLM()
    answer = generate_answer("how long does it take?", hits, llm)
    assert answer == "Answer [rcp_x]."  # stripped
    system, user = llm.calls[0]
    assert system == SYSTEM_PROMPT
    assert build_context(hits) in user


def test_no_hits_means_no_model_call_and_an_explicit_answer():
    llm = RecordingLLM()
    assert generate_answer("anything", [], llm) == NO_HITS_ANSWER
    assert llm.calls == []


def test_the_model_is_told_to_refuse_when_the_context_does_not_answer(sample_index):
    llm = RecordingLLM(reply=f"This is {NOT_IN_COLLECTION}.")
    answer = generate_answer("what wine goes with it?", top_hits(sample_index), llm)
    assert NOT_IN_COLLECTION in answer
