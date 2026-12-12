# Recipe Book RAG

A local recipe search. Describe what you want to cook ("quick vegan lentil curry, under 20 minutes"), and the app
finds matching recipes from your own collection, explains why each one matched, and answers questions about them
with citations.

Hard constraints are enforced in code, not left to the language model. A recipe that breaks a dietary rule or an
excluded ingredient is never returned, and an answer that names an excluded ingredient gets a visible warning.

> **Informational aid only.** This is not medical or allergy advice. For severe allergies, check the product label
> and ask your doctor.

The full requirements are in [`SPECIFICATION.md`](SPECIFICATION.md).

## Features

- **Ingestion from JSON or Markdown** with front matter. Re-running it updates changed recipes and skips unchanged ones.
- **Hybrid retrieval:** hard filters first (dietary, excluded and required ingredients, cooking time, cuisine, meal type),
  then semantic search, with optional keyword (BM25) search merged in.
- **Ingredient aliases:** excluding `dairy` also excludes milk, butter, cheese, and the other members of its group.
- **Natural-language requests** are read into structured filters. The parser checks the output, retries once,
  and otherwise falls back to a plain text search with a visible warning.
- **Review before searching:** the filters read from your request appear as chips you can remove or add to.
- **Grounded answers** that cite recipe IDs. The answer may only use the retrieved recipes. Citations and
  excluded-ingredient mentions are checked after generation.
- **Follow-up questions** such as "make the second one vegetarian" are answered from the last results.
- **Streamlit page** with a filter sidebar, recipe cards, and an answer panel.

## Requirements

- Python 3.11 or newer (developed on 3.14)
- Windows, macOS, or Linux
- An Anthropic API key, **optional**. Without one the app runs in retrieval-only mode: no request parsing,
  no answers, and no follow-ups.
- The first run downloads the embedding model (`sentence-transformers/all-MiniLM-L6-v2`), which needs internet access once.

## Setup

```bash
python -m venv .venv
# Windows:      .venv\Scripts\activate
# macOS/Linux:  source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # Windows: copy .env.example .env
```

Edit `.env` and set `ANTHROPIC_API_KEY`. Leave it as the placeholder to run without an API key.
`.env` is git-ignored and must never be committed.

## Build the index

The repository includes 20 sample recipes in `data/recipes/sample/`. Build the index from them:

```bash
python -m recipe_rag.ingest
```

Check what was indexed:

```bash
python -m recipe_rag.ingest --stats
```

Rebuild from scratch (deletes the index first):

```bash
python -m recipe_rag.ingest --rebuild
```

Use another folder of recipes:

```bash
python -m recipe_rag.ingest --source path/to/recipes
```

Ingestion reports each skipped file with its reason and keeps going. A recipe is skipped when it has no title or no ingredients.

## Run the app

From the project root:

```bash
python -m streamlit run recipe_rag/ui/app.py
```

Then open the address Streamlit prints (usually http://localhost:8501).

1. Describe what you want in the chat box. If an API key is set, the filters read from your request appear as chips.
2. Remove a chip with its ✕, or add a filter. Sidebar choices are added to the filters from the request.
3. Press **Find recipes**. Recipe cards and an answer appear.
4. Ask a follow-up, such as "which of them is quickest?", to question the last results without a new search.

## Adding your own recipes

Put JSON or Markdown files in a folder and run the ingest command with `--source`. Each recipe needs at least:

- `id`, for example `rcp_0001`. IDs must be unique across the folder.
- `title`
- `ingredients`: a list. Each item has `raw`, `name`, `quantity`, `unit`, and `optional`.
- `instructions`: a list of steps.

Optional fields include `cuisine`, `meal_type`, `servings`, `prep_minutes`, `cook_minutes`, `dietary_tags`, and `tags`.
See `data/recipes/sample/sample_recipes.json` for a complete example.

Only add recipes you have the right to use. Recipe data under `data/recipes/` is git-ignored, except the sample folder.

## Configuration

| File | Purpose |
|------|---------|
| `.env` | `ANTHROPIC_API_KEY`; optional `RECIPE_RAG_LLM_MODEL` override. Not committed. |
| `config/settings.yaml` | LLM model and limits, embedding model, `top_k`, BM25 on or off, conversation window, paths |
| `config/ingredient_synonyms.yaml` | Maps variant names to one ingredient, e.g. `tomatoes: tomato` |
| `config/dietary_rules.yaml` | Ingredient rules that remove dietary tags and add allergen and category tags |
| `config/exclusion_aliases.yaml` | Alias groups, e.g. `dairy: [milk, butter, cheese, ...]` |

Rules can only remove a dietary tag or add an allergen or category tag. They never add a diet, so a wrong rule fails safe.

## Tests

```bash
python -m pytest
```

The suite covers ingestion, normalization, tagging, hard filters, retrieval, parsing with a fake model, the
answer, citation and constraint checks, conversation handling, and the page's helper functions. It does not
call the Anthropic API or download the embedding model; tests use a fake model and a deterministic fake embedder.
The full run takes a few minutes.

## Project layout

```
recipe_rag/
  config.py            loads config/*.yaml and .env
  models.py            recipe schema, controlled vocabularies, StructuredQuery
  ingest/              loaders, normalizer, tagger, indexer (SQLite + Chroma), pipeline, CLI
  query/               parser (LLM -> filters), filters, chips, answer, citations, verifier, conversation
  retrieval/           hybrid retrieval, vector search, BM25
  ui/                  Streamlit page (app.py) and its helpers (state.py)
config/                YAML settings and rules
data/recipes/sample/   sample recipes
tests/                 pytest suite
```

## Status and limitations

- **Not built yet:** the command-line interface with `--json` (FR-20). The `python -m recipe_rag` command only prints the version.
- **Live language-model behaviour is not verified by the test suite.** The tests use fake models. Parsing, answer quality,
  and how well the model follows the grounding rules need a manual check with an API key.
- **Citation and constraint checks are text-based.** A recipe that is paraphrased rather than named is not caught.
  The constraint check also errs toward flagging, so "ice cream" triggers a `cream` exclusion.
- **Dietary tags come from rules and source data.** Check the ingredient list and labels yourself, especially for allergies.
- **Filters are not carried into new searches automatically.** Each new request is read fresh, so a constraint from an
  earlier turn must be repeated unless it is a follow-up question.

## Privacy

Recipe data stays on your computer. The text of your requests and the retrieved recipe text are sent to the
Anthropic API to read filters and write answers, when an API key is set. No personal data is stored by the app.
