"""Grounded answer generation (SPECIFICATION.md FR-15, section 7.5).

The model sees only the retrieved recipes as numbered context blocks. It is told to answer from them, to say
"not in the collection" when they do not answer the question, and to cite recipe IDs. Citation checks are FR-16
and the forbidden-ingredient check is FR-17; neither is here yet.

The LLM is passed in as a callable (the same LLMCall type as the parser), so tests use a fake.
"""

from __future__ import annotations

from collections.abc import Sequence

from recipe_rag.query.parser import LLMCall
from recipe_rag.retrieval.hybrid import Hit

NOT_IN_COLLECTION = "not in the collection"

NO_HITS_ANSWER = (
    "There is no recipe in the collection that matches these constraints, "
    "so I cannot answer from the collection."
)

SYSTEM_PROMPT = f"""You answer questions about recipes using ONLY the numbered recipe blocks in the user message.

Rules:
- Use only facts found in the recipe blocks. Do not use outside knowledge about cooking.
- If the blocks do not answer the question, say "{NOT_IN_COLLECTION}". Do not guess.
- When you mention a recipe, cite it by its ID in square brackets, for example [rcp_0001].
- Do not add an ingredient that the chosen recipe does not list. If you suggest one anyway, mark it as "suggestion".
- Keep the answer short and plain.
- Earlier turns of the conversation, if given, only show what the user is referring to (for example "the second one").
  They are not a source of facts. Every fact must come from the recipe blocks.
"""


def build_context(hits: Sequence[Hit]) -> str:
    """Numbered context blocks, one per recipe, each with its ID so the model can cite it."""
    blocks = []
    for number, hit in enumerate(hits, start=1):
        blocks.append(f"[Recipe {number}] ID: {hit.recipe_id}\nTitle: {hit.title}\n{hit.document}")
    return "\n\n".join(blocks)


def answer_prompt(question: str, hits: Sequence[Hit], history: str = "") -> str:
    earlier = f"Earlier in this conversation:\n{history}\n\n" if history else ""
    return f"{earlier}Recipes:\n\n{build_context(hits)}\n\nQuestion: {question}"


def generate_answer(question: str, hits: Sequence[Hit], llm: LLMCall, *, history: str = "") -> str:
    """Answer from the retrieved recipes only. With no recipes, no model call is made (FR-11).

    `history` is the recent conversation (FR-18). It helps resolve references and is not a source of facts.
    """
    if not hits:
        return NO_HITS_ANSWER
    return llm(SYSTEM_PROMPT, answer_prompt(question, hits, history)).strip()
