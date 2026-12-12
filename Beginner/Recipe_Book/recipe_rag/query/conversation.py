"""Multi-turn follow-ups in one session (SPECIFICATION.md FR-18).

A question is a follow-up when it refers to the last results ("the second one", "that", "them") and there are
results to refer to. A follow-up is answered from those results, with no new search. Any other question runs
a new search. Only the last `conversation.max_history_turns` turns (5 by default) are sent as context.

Rules the session follows:
  - Ordinal references ("first" ... "fifth", "last") point at one recipe in the last results.
  - Other references ("it", "that", "them", "those", "these", "one", "ones") point at all of the last results.
  - History is context for the model only. It is never a source of facts (see answer.py).
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field

from recipe_rag.config import load_settings
from recipe_rag.query.answer import generate_answer
from recipe_rag.query.parser import LLMCall
from recipe_rag.retrieval.hybrid import Hit

ORDINALS = {"first": 0, "second": 1, "third": 2, "fourth": 3, "fifth": 4, "last": -1}
_REFERENCE = re.compile(
    r"\b(first|second|third|fourth|fifth|last|it|that|this|them|those|these|one|ones)\b", re.IGNORECASE
)

SearchFn = Callable[[str], Sequence[Hit]]


@dataclass(frozen=True)
class Turn:
    question: str
    answer: str
    hits: tuple[Hit, ...]
    follow_up: bool


@dataclass
class TurnResult:
    answer: str
    hits: tuple[Hit, ...]
    follow_up: bool


@dataclass
class Conversation:
    max_turns: int | None = None
    turns: list[Turn] = field(default_factory=list)

    def __post_init__(self) -> None:
        if self.max_turns is None:
            self.max_turns = int(load_settings()["conversation"]["max_history_turns"])

    def recent(self) -> list[Turn]:
        return self.turns[-self.max_turns:] if self.max_turns > 0 else []

    def last_hits(self) -> tuple[Hit, ...]:
        for turn in reversed(self.turns):
            if turn.hits:
                return turn.hits
        return ()

    def is_follow_up(self, question: str) -> bool:
        return bool(self.last_hits()) and _REFERENCE.search(question) is not None

    def referenced_hits(self, question: str) -> tuple[Hit, ...]:
        """The prior results the question points at. Ordinals pick one recipe; other references pick all."""
        hits = self.last_hits()
        for word in re.findall(r"[A-Za-z]+", question.lower()):
            if word in ORDINALS:
                index = ORDINALS[word]
                if -len(hits) <= index < len(hits):
                    return (hits[index],)
        return hits

    def history_text(self) -> str:
        """The last turns as plain text for the model. Empty when there are none."""
        lines = []
        for turn in self.recent():
            lines.append(f"User: {turn.question}")
            if turn.hits:
                listed = "; ".join(f"{i}. {h.recipe_id} {h.title}" for i, h in enumerate(turn.hits, start=1))
                lines.append(f"Results shown: {listed}")
            lines.append(f"Assistant: {turn.answer}")
        return "\n".join(lines)

    def ask(self, question: str, llm: LLMCall, search: SearchFn, *, new_search: bool = False) -> TurnResult:
        """Answer one question in this session and record the turn.

        `search` runs a new retrieval for non-follow-up questions and returns the hits.
        `new_search=True` forces a search even if the wording looks like a follow-up (the UI sets it
        when the user has confirmed filters for a new request).
        """
        follow_up = not new_search and self.is_follow_up(question)
        hits = self.referenced_hits(question) if follow_up else tuple(search(question))
        answer = generate_answer(question, hits, llm, history=self.history_text())
        self.turns.append(Turn(question=question, answer=answer, hits=hits, follow_up=follow_up))
        return TurnResult(answer=answer, hits=hits, follow_up=follow_up)
