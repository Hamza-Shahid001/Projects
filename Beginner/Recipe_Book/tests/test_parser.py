"""Query parser tests (FR-12). The LLM is always a fake; no API calls are made."""

import json

import pytest

from recipe_rag.query.parser import ParseError, build_system_prompt, make_anthropic_llm, parse_query


def fake_llm(reply: str):
    calls = []

    def call(system: str, user: str) -> str:
        calls.append((system, user))
        return reply

    call.calls = calls
    return call


def test_parses_the_fr12_example_into_a_structured_query():
    reply = json.dumps({
        "text": "lentil curry", "include_ingredients": ["lentil"], "exclude_ingredients": [],
        "dietary": ["vegan"], "max_minutes": 20, "cuisine": ["indian"], "meal_type": None,
    })
    llm = fake_llm(reply)
    query = parse_query("quick vegan lentil curry, indian, under 20 minutes", llm)
    assert query.text == "lentil curry"
    assert query.include_ingredients == ["lentil"]
    assert query.dietary == ["vegan"]
    assert query.max_minutes == 20
    assert query.cuisine == ["indian"]
    assert query.meal_type is None


def test_sends_the_schema_prompt_and_the_user_text():
    llm = fake_llm(json.dumps({"text": "soup"}))
    parse_query("a soup please", llm)
    system, user = llm.calls[0]
    assert user == "a soup please"
    assert system == build_system_prompt()
    assert "vegan" in system and "breakfast" in system  # controlled vocabularies are in the prompt
    assert "Never invent constraints" in system


def test_accepts_a_json_code_fence():
    reply = "```json\n" + json.dumps({"text": "pasta", "meal_type": "dinner"}) + "\n```"
    query = parse_query("pasta for dinner", fake_llm(reply))
    assert query.meal_type == "dinner"


def test_missing_fields_default_to_empty():
    query = parse_query("anything", fake_llm("{}"))
    assert query.text == "" and query.dietary == [] and query.max_minutes is None


@pytest.mark.parametrize("reply", ["not json at all", "[1, 2, 3]", ""])
def test_non_object_or_invalid_json_raises(reply):
    with pytest.raises(ParseError):
        parse_query("x", fake_llm(reply))


def test_unknown_field_is_rejected():
    with pytest.raises(ParseError, match="unknown field"):
        parse_query("x", fake_llm(json.dumps({"text": "x", "calories": 300})))


def test_wrong_type_is_rejected():
    with pytest.raises(ParseError, match="schema validation"):
        parse_query("x", fake_llm(json.dumps({"max_minutes": "twenty"})))


def test_negative_time_is_rejected():
    with pytest.raises(ParseError, match="schema validation"):
        parse_query("x", fake_llm(json.dumps({"max_minutes": -5})))


def test_dietary_value_outside_the_vocabulary_is_rejected():
    with pytest.raises(ParseError, match="unsupported dietary"):
        parse_query("x", fake_llm(json.dumps({"dietary": ["keto"]})))


def test_meal_type_outside_the_vocabulary_is_rejected():
    with pytest.raises(ParseError, match="unsupported meal_type"):
        parse_query("x", fake_llm(json.dumps({"meal_type": "brunch"})))


def test_no_api_key_means_no_llm_is_built(monkeypatch):
    monkeypatch.delenv("ANTHROPIC_API_KEY", raising=False)
    with pytest.raises(RuntimeError, match="retrieval-only"):
        make_anthropic_llm()


# ----- FR-13: retry once, then fall back to text-only search with a warning ----------------

from recipe_rag.query.parser import FALLBACK_WARNING, LLM_UNAVAILABLE_WARNING, parse_with_fallback  # noqa: E402


def scripted_llm(*replies):
    """Returns each reply in turn; an Exception instance is raised instead."""
    calls = []
    queue = list(replies)

    def call(system: str, user: str) -> str:
        calls.append(user)
        item = queue.pop(0)
        if isinstance(item, Exception):
            raise item
        return item

    call.calls = calls
    return call


def test_valid_first_reply_needs_no_retry_or_warning():
    llm = scripted_llm(json.dumps({"dietary": ["vegan"]}))
    outcome = parse_with_fallback("vegan soup", llm)
    assert outcome.query.dietary == ["vegan"]
    assert outcome.warning is None and outcome.fallback is False
    assert len(llm.calls) == 1


def test_one_bad_reply_is_retried_with_the_error_and_then_succeeds():
    llm = scripted_llm("not json", json.dumps({"max_minutes": 15}))
    outcome = parse_with_fallback("quick dinner", llm)
    assert outcome.query.max_minutes == 15
    assert outcome.warning is None and outcome.fallback is False
    assert len(llm.calls) == 2
    assert "previous reply was rejected" in llm.calls[1]
    assert "not valid JSON" in llm.calls[1]


def test_two_bad_replies_fall_back_to_text_only_with_a_warning():
    llm = scripted_llm("nope", json.dumps({"dietary": ["keto"]}))
    outcome = parse_with_fallback("keto soup", llm)
    assert outcome.fallback is True
    assert outcome.warning == FALLBACK_WARNING
    assert outcome.query.text == "keto soup"
    assert outcome.query.dietary == []  # no invented filters
    assert len(llm.calls) == 2  # exactly one retry


def test_llm_outage_falls_back_without_a_retry():
    llm = scripted_llm(ConnectionError("network down"))
    outcome = parse_with_fallback("soup", llm)
    assert outcome.fallback is True
    assert outcome.warning == LLM_UNAVAILABLE_WARNING
    assert len(llm.calls) == 1


def test_outage_during_the_retry_also_falls_back():
    llm = scripted_llm("not json", TimeoutError("slow"))
    outcome = parse_with_fallback("soup", llm)
    assert outcome.fallback is True
    assert outcome.warning == LLM_UNAVAILABLE_WARNING
    assert outcome.query.text == "soup"
