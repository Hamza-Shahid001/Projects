"""Recipe search page (SPECIFICATION.md FR-19, with FR-13 to FR-18 behind it).

Run from the project root:  python -m streamlit run recipe_rag/ui/app.py

Flow:
  1. The sidebar holds the user's own filters: dietary, include/exclude ingredients, time, cuisine, meal type.
  2. A new question is read by the parser (FR-12/13). Its filters appear as chips (FR-14) that can be removed.
     Nothing is searched until the user presses "Find recipes".
  3. A follow-up ("the second one") is answered from the last results (FR-18), with no new search.
  4. The results show recipe cards, and the answer shows its citation check (FR-16) and constraint check (FR-17).

Without ANTHROPIC_API_KEY the page runs retrieval only: no parsing, no answers, no follow-ups.
"""

from __future__ import annotations

import sys
from pathlib import Path

import streamlit as st

ROOT = Path(__file__).resolve().parents[2]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from recipe_rag.config import ROOT as PROJECT_ROOT, load_settings  # noqa: E402
from recipe_rag.ingest.indexer import IndexStore  # noqa: E402
from recipe_rag.ingest.pipeline import make_sentence_transformer_embedder  # noqa: E402
from recipe_rag.models import ALLOWED_DIETARY, ALLOWED_MEAL_TYPES, StructuredQuery  # noqa: E402
from recipe_rag.query.chips import ADDABLE_KINDS, add_filter, filter_chips, filters_applied_line, remove_chip  # noqa: E402
from recipe_rag.query.citations import check_citations  # noqa: E402
from recipe_rag.query.conversation import Conversation  # noqa: E402
from recipe_rag.query.filters import expand_exclusions  # noqa: E402
from recipe_rag.query.parser import make_anthropic_llm, parse_with_fallback  # noqa: E402
from recipe_rag.query.verifier import verify_answer, with_violation_warning  # noqa: E402
from recipe_rag.retrieval.hybrid import RetrievalResult, no_match_message, retrieve  # noqa: E402
from recipe_rag.ui.state import cuisine_options, ingredients_by_id, merge_filters, parse_list  # noqa: E402

SAFETY_NOTE = (
    "This is an informational aid, not medical or allergy advice. For severe allergies, "
    "check the product label and ask your doctor. Your request text is sent to the Anthropic API "
    "to read the filters and write answers; recipe data stays on this computer."
)
NO_KEY_NOTE = "No ANTHROPIC_API_KEY is set. Showing retrieval only: filters are not read and there are no answers."


def _paths():
    paths = load_settings()["paths"]
    return PROJECT_ROOT / paths["sqlite_path"], PROJECT_ROOT / paths["chroma_dir"]


@st.cache_resource
def _store():
    sqlite_path, chroma_dir = _paths()
    return IndexStore(sqlite_path, chroma_dir)


@st.cache_resource
def _embedder():
    return make_sentence_transformer_embedder(load_settings()["embeddings"]["model"])


def _llm_or_none():
    try:
        return make_anthropic_llm()
    except RuntimeError:
        return None


# ----- sidebar ------------------------------------------------------------------------------

def sidebar_filters(cuisines: list[str]) -> StructuredQuery:
    st.sidebar.header("Filters")
    st.sidebar.caption("Your choices add to the filters read from your request.")
    dietary = [d for d in sorted(ALLOWED_DIETARY) if st.sidebar.checkbox(d, key=f"diet:{d}")]
    include = parse_list(st.sidebar.text_input("Must include (comma-separated)", key="include_box"))
    exclude = parse_list(st.sidebar.text_input("Must not include (comma-separated)", key="exclude_box"))
    max_minutes = None
    if st.sidebar.checkbox("Limit cooking time", key="time_on"):
        max_minutes = st.sidebar.slider("Max total minutes", 5, 180, 30, 5, key="time_slider")
    cuisine = []
    if cuisines:
        choice = st.sidebar.selectbox("Cuisine", ["Any", *cuisines], key="cuisine_box")
        cuisine = [] if choice == "Any" else [choice]
    meal = st.sidebar.selectbox("Meal type", ["Any", *sorted(ALLOWED_MEAL_TYPES)], key="meal_box")
    return StructuredQuery(
        include_ingredients=include,
        exclude_ingredients=exclude,
        dietary=dietary,
        max_minutes=max_minutes,
        cuisine=cuisine,
        meal_type=None if meal == "Any" else meal,
    )


# ----- state --------------------------------------------------------------------------------

def _init_state() -> None:
    if "session" not in st.session_state:
        st.session_state.session = None  # built once the page knows the index is there
        st.session_state.pending = None  # {"question", "parsed", "warning"} awaiting confirmation
        st.session_state.last = None  # {"result", "query", "question", "answer", "warning"}


def _run_new_search(question: str, query: StructuredQuery, llm, store, embed) -> None:
    """Retrieve for a new question. With an LLM, the turn is recorded so follow-ups can use it."""
    captured: dict[str, RetrievalResult] = {}

    def search(_: str):
        captured["result"] = retrieve(store, query, embed)
        return captured["result"].hits

    if llm is not None:
        turn = st.session_state.session.ask(question, llm, search, new_search=True)
        answer = turn.answer
    else:
        search(question)
        answer = None
    st.session_state.last = {
        "result": captured["result"], "query": query, "question": question, "answer": answer,
    }
    st.session_state.pending = None


def _run_follow_up(question: str, llm) -> None:
    turn = st.session_state.session.ask(question, llm, search=lambda _: ())
    last = st.session_state.last or {}
    st.session_state.last = {**last, "question": question, "answer": turn.answer,
                             "result": RetrievalResult(hits=list(turn.hits), candidates=len(turn.hits),
                                                       no_match=False, constraints=[])}


# ----- rendering ----------------------------------------------------------------------------

def render_pending(llm) -> None:
    pending = st.session_state.pending
    st.subheader("Filters from your request")
    if pending["warning"]:
        st.warning(pending["warning"])
    parsed: StructuredQuery = pending["parsed"]
    chips = filter_chips(parsed)
    if not chips:
        st.caption("No filters read from the request. Sidebar choices still apply.")
    else:
        st.caption(filters_applied_line(parsed))
        columns = st.columns(min(len(chips), 6))
        for column, chip in zip(columns, chips):
            with column:
                if st.button(f"{chip.text}  ✕", key=f"chip:{chip.key}"):
                    st.session_state.pending = {**pending, "parsed": remove_chip(parsed, chip.key)}
                    st.rerun()
    with st.expander("Add a filter"):
        kind = st.selectbox("Kind", ADDABLE_KINDS, key="add_kind")
        if kind == "max_minutes":
            value: str | int = st.number_input("Minutes", min_value=0, value=30, step=5, key="add_minutes")
        else:
            value = st.text_input("Value", key="add_value")
        if st.button("Add filter"):
            try:
                st.session_state.pending = {**pending, "parsed": add_filter(parsed, kind, value)}
                st.rerun()
            except ValueError as exc:
                st.error(str(exc))


def render_recipe_cards(result: RetrievalResult, sqlite_path: Path) -> None:
    if result.no_match:
        st.warning(no_match_message(result))
        return
    if not result.hits:
        return
    names = ingredients_by_id(sqlite_path, [h.recipe_id for h in result.hits])
    st.subheader("Recipes")
    for hit in result.hits:
        with st.container(border=True):
            time = f"{hit.total_minutes} min" if hit.total_minutes is not None else "time not listed"
            st.markdown(f"**{hit.title}**  \n`{hit.recipe_id}` · {time} · from {hit.source_file}")
            st.caption("Ingredients: " + ", ".join(names.get(hit.recipe_id, [])))
            why = []
            if hit.matched_filters:
                why.append("matches " + "; ".join(hit.matched_filters))
            if hit.semantic_score is not None:
                why.append(f"similarity {hit.semantic_score:.2f}")
            if hit.missing_optional_ingredients:
                why.append("optional, not in your request: " + ", ".join(hit.missing_optional_ingredients))
            if why:
                st.caption(" · ".join(why))


def render_answer(last: dict, sqlite_path: Path) -> None:
    answer = last.get("answer")
    if answer is None:
        return
    hits = last["result"].hits
    query: StructuredQuery = last["query"]
    citation = check_citations(answer, hits)
    if hits:
        excluded = expand_exclusions(query.exclude_ingredients)
        ids = [h.recipe_id for h in hits]
        verdict = verify_answer(answer, excluded, recipe_ingredients=ingredients_by_id(sqlite_path, ids))
        answer = with_violation_warning(answer, verdict)
    st.subheader("Answer")
    st.markdown(answer)
    if hits and not citation.ok:
        st.warning("Citation check: " + "; ".join(citation.problems))


# ----- page ---------------------------------------------------------------------------------

def main() -> None:
    st.set_page_config(page_title="Recipe search", layout="wide")
    st.title("Recipe search")
    st.caption(SAFETY_NOTE)
    _init_state()

    sqlite_path, _ = _paths()
    store = _store()
    if not store.exists():
        st.error("No recipe index yet. Run: python -m recipe_rag.ingest")
        st.stop()
    if st.session_state.session is None:
        st.session_state.session = Conversation()

    user_filters = sidebar_filters(cuisine_options(sqlite_path))
    llm = _llm_or_none()
    if llm is None:
        st.info(NO_KEY_NOTE)

    last = st.session_state.last
    if last:
        st.markdown(f"**You asked:** {last['question']}")
        render_answer(last, sqlite_path)
        render_recipe_cards(last["result"], sqlite_path)

    if st.session_state.pending:
        render_pending(llm)
        if st.button("Find recipes", type="primary"):
            pending = st.session_state.pending
            query = merge_filters(pending["parsed"], user_filters)
            if not query.text:
                query = query.model_copy(update={"text": pending["question"]})
            _run_new_search(pending["question"], query, llm, store, _embedder())
            st.rerun()

    question = st.chat_input("Describe what you want to cook, or ask a follow-up")
    if question:
        if llm is None:
            _run_new_search(question, merge_filters(StructuredQuery(text=question), user_filters),
                            None, store, _embedder())
        elif st.session_state.session.is_follow_up(question):
            _run_follow_up(question, llm)
        else:
            parsed = parse_with_fallback(question, llm)
            st.session_state.pending = {"question": question, "parsed": parsed.query, "warning": parsed.warning}
        st.rerun()


main()
