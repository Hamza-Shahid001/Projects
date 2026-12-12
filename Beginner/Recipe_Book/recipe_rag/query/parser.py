"""Query parser (SPECIFICATION.md FR-12, section 7.4): natural-language query -> StructuredQuery.

The LLM is passed in as a callable, so tests use a fake and the app can run without an API key.
parse_with_fallback adds the FR-13 retry and fallback on top of parse_query.
"""

from __future__ import annotations

import json
import os
import re
from collections.abc import Callable
from dataclasses import dataclass

from pydantic import ValidationError

from recipe_rag.config import load_settings
from recipe_rag.models import (
    ALLOWED_DIETARY,
    ALLOWED_MEAL_TYPES,
    StructuredQuery,
)

# (system_prompt, user_message) -> raw model text
LLMCall = Callable[[str, str], str]

FIELDS = ("text", "include_ingredients", "exclude_ingredients", "dietary", "max_minutes", "cuisine", "meal_type")


class ParseError(ValueError):
    """The model output was not a valid structured query."""


SYSTEM_PROMPT = """You convert a recipe search request into one JSON object. Output JSON only, no prose.

Fields (use exactly these keys):
- "text": string, the remaining free-text description of the dish (may be "").
- "include_ingredients": list of strings, ingredients the recipe must contain.
- "exclude_ingredients": list of strings, ingredients or groups the recipe must not contain (e.g. "dairy").
- "dietary": list, each one of: {dietary}.
- "max_minutes": integer or null, maximum total cooking time in minutes.
- "cuisine": list of lowercase strings.
- "meal_type": one of {meal_types}, or null.

Rules:
- Use null or [] for anything the request does not specify.
- Never invent constraints. If the request does not say it, leave it out.
- Do not add explanations or markdown.
"""


def build_system_prompt() -> str:
    return SYSTEM_PROMPT.format(
        dietary=", ".join(sorted(ALLOWED_DIETARY)),
        meal_types=", ".join(sorted(ALLOWED_MEAL_TYPES)),
    )


def _extract_json(raw: str) -> str:
    """Strip an optional ```json fence and surrounding whitespace."""
    fenced = re.search(r"```(?:json)?\s*(.*?)```", raw, re.DOTALL)
    return (fenced.group(1) if fenced else raw).strip()


def parse_query(user_text: str, llm: LLMCall, *, retry_note: str | None = None) -> StructuredQuery:
    """Parse one request into a validated StructuredQuery. Raises ParseError if the output is unusable.

    `retry_note` is set on the second attempt: it carries the rejected reply and why it was rejected (FR-13).
    """
    message = user_text if retry_note is None else f"{user_text}\n\n{retry_note}"
    raw = llm(build_system_prompt(), message)
    try:
        data = json.loads(_extract_json(raw))
    except json.JSONDecodeError as exc:
        raise ParseError(f"model output is not valid JSON: {exc.msg}") from exc
    if not isinstance(data, dict):
        raise ParseError("model output is not a JSON object")

    unknown = sorted(set(data) - set(FIELDS))
    if unknown:
        raise ParseError(f"unknown field(s): {', '.join(unknown)}")

    try:
        query = StructuredQuery.model_validate(data)
    except ValidationError as exc:
        raise ParseError(f"schema validation failed: {exc.errors()[0]['msg']}") from exc

    bad_dietary = sorted(set(query.dietary) - ALLOWED_DIETARY)
    if bad_dietary:
        raise ParseError(f"unsupported dietary value(s): {', '.join(bad_dietary)}")
    if query.meal_type is not None and query.meal_type not in ALLOWED_MEAL_TYPES:
        raise ParseError(f"unsupported meal_type: {query.meal_type}")

    return query


FALLBACK_WARNING = (
    "Could not read the filters from your request, so the search uses your words only. "
    "Check the filter chips before relying on the results."
)
LLM_UNAVAILABLE_WARNING = (
    "The language model is unavailable right now, so the search uses your words only."
)


@dataclass(frozen=True)
class ParseOutcome:
    query: StructuredQuery
    warning: str | None  # shown to the user when set
    fallback: bool  # True when the query is text-only because parsing failed


def parse_with_fallback(user_text: str, llm: LLMCall) -> ParseOutcome:
    """FR-13: parse, retry once with the error, then fall back to plain semantic search with a warning.

    A failed or unreachable LLM call also falls back. It is not retried beyond the one retry here.
    """
    try:
        return ParseOutcome(query=parse_query(user_text, llm), warning=None, fallback=False)
    except ParseError as first:
        first_error = str(first)
    except Exception:  # network, auth, timeout: no point asking again straight away
        return ParseOutcome(query=StructuredQuery(text=user_text), warning=LLM_UNAVAILABLE_WARNING, fallback=True)

    note = (f"Your previous reply was rejected: {first_error}. "
            "Reply again with corrected JSON only, following the rules above.")
    try:
        return ParseOutcome(query=parse_query(user_text, llm, retry_note=note), warning=None, fallback=False)
    except ParseError:
        return ParseOutcome(query=StructuredQuery(text=user_text), warning=FALLBACK_WARNING, fallback=True)
    except Exception:
        return ParseOutcome(query=StructuredQuery(text=user_text), warning=LLM_UNAVAILABLE_WARNING, fallback=True)


def make_anthropic_llm() -> LLMCall:
    """LLM call backed by the Anthropic API. Reads ANTHROPIC_API_KEY from the environment (NFR-7).

    Raises RuntimeError if no key is set, so the app can switch to retrieval-only mode.
    """
    api_key = os.environ.get("ANTHROPIC_API_KEY", "").strip()
    if not api_key or api_key == "your-api-key-here":
        raise RuntimeError("ANTHROPIC_API_KEY is not set. The app runs in retrieval-only mode.")

    import anthropic  # imported here so the rest of the package works without the SDK configured

    settings = load_settings()["llm"]
    model = os.environ.get("RECIPE_RAG_LLM_MODEL", settings["model"])
    client = anthropic.Anthropic(api_key=api_key, timeout=settings["timeout_seconds"],
                                 max_retries=settings["max_retries"])

    def call(system: str, user: str) -> str:
        response = client.messages.create(
            model=model,
            max_tokens=settings["max_output_tokens"],
            system=system,
            messages=[{"role": "user", "content": user}],
        )
        return "".join(block.text for block in response.content if block.type == "text")

    return call
