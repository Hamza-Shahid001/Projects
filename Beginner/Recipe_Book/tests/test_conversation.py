"""Multi-turn session tests (FR-18). Real retrieval on the sample index; the LLM is a fake."""

from recipe_rag.models import StructuredQuery
from recipe_rag.query.answer import SYSTEM_PROMPT
from recipe_rag.query.conversation import Conversation
from recipe_rag.retrieval.hybrid import retrieve
from tests.conftest import fake_embed


class RecordingLLM:
    def __init__(self):
        self.calls: list[tuple[str, str]] = []

    def __call__(self, system: str, user: str) -> str:
        self.calls.append((system, user))
        return "Here is an answer."


def make_search(sample_index, log):
    def search(question: str):
        log.append(question)
        return retrieve(sample_index, StructuredQuery(text=question), fake_embed, top_k=3).hits
    return search


def test_first_question_runs_a_new_search(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    result = session.ask("lemon chicken rice", llm, make_search(sample_index, log))
    assert log == ["lemon chicken rice"]
    assert result.follow_up is False
    assert len(result.hits) == 3


def test_ordinal_follow_up_uses_the_named_prior_result_without_searching(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, log)
    first = session.ask("lemon chicken rice", llm, search)

    follow = session.ask("make the second one vegetarian", llm, search)
    assert follow.follow_up is True
    assert log == ["lemon chicken rice"]  # no second search
    assert follow.hits == (first.hits[1],)


def test_general_reference_points_at_all_prior_results(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, log)
    first = session.ask("lemon chicken rice", llm, search)
    follow = session.ask("which of them is quickest?", llm, search)
    assert follow.follow_up is True
    assert follow.hits == first.hits


def test_out_of_range_ordinal_falls_back_to_all_prior_results(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, log)
    first = session.ask("lemon chicken rice", llm, search)  # 3 results
    follow = session.ask("the fifth one please", llm, search)
    assert follow.hits == first.hits


def test_a_question_without_a_reference_is_a_new_search(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, log)
    session.ask("lemon chicken rice", llm, search)
    result = session.ask("a quick breakfast", llm, search)
    assert result.follow_up is False
    assert log == ["lemon chicken rice", "a quick breakfast"]


def test_a_reference_with_no_prior_results_is_a_new_search(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    result = session.ask("make the second one vegetarian", llm, make_search(sample_index, log))
    assert result.follow_up is False
    assert log == ["make the second one vegetarian"]


def test_previous_turn_appears_in_the_prompt_as_history(sample_index):
    llm = RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, [])
    session.ask("lemon chicken rice", llm, search)
    session.ask("make the second one vegetarian", llm, search)

    _, user = llm.calls[-1]
    assert "Earlier in this conversation:" in user
    assert "User: lemon chicken rice" in user
    assert "Results shown: 1." in user


def test_history_is_limited_to_the_last_five_turns(sample_index):
    llm = RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, [])
    questions = [f"question number {i}" for i in range(7)]
    for question in questions:
        session.ask(question, llm, search)

    history = session.history_text()
    assert "question number 1" not in history  # dropped: it is turn 2 of 7
    assert "question number 2" in history
    assert "question number 6" in history
    assert len(session.recent()) == 5


def test_default_window_comes_from_settings():
    assert Conversation().max_turns == 5


def test_system_prompt_says_history_is_not_a_source_of_facts():
    assert "not a source of facts" in SYSTEM_PROMPT


def test_new_search_flag_forces_a_search_even_when_wording_looks_like_a_follow_up(sample_index):
    log, llm = [], RecordingLLM()
    session = Conversation(max_turns=5)
    search = make_search(sample_index, log)
    session.ask("lemon chicken rice", llm, search)
    result = session.ask("a one pot dinner", llm, search, new_search=True)  # "one" would look like a reference
    assert result.follow_up is False
    assert log == ["lemon chicken rice", "a one pot dinner"]
