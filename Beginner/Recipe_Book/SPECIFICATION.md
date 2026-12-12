# Recipe Book RAG — Project Specification

**Project:** Recipe Book RAG
**Summary:** A Retrieval-Augmented Generation (RAG) application that answers natural-language cooking questions over a recipe collection, with hard filtering by ingredients, dietary constraints, and other metadata.
**Status:** Draft v1.0
**Location:** `F:\IT Applications\Projects\Beginner\Recipe_Book`

---

## 1. Goals and Non-Goals

### 1.1 Goals
- Let a user ask questions such as *"What can I cook with chicken and rice that is gluten-free and takes under 30 minutes?"* and receive relevant recipes grounded in the collection.
- Enforce **dietary and ingredient constraints as hard filters**, not just soft semantic hints. A recipe that contains a forbidden ingredient must never be returned for a constraint that excludes it.
- Ground every generated answer in retrieved recipes and cite the source recipe(s).
- Be simple enough for a beginner-level project, with clear modules that can be extended.

### 1.2 Non-Goals (v1)
- No user accounts, authentication, or multi-user profiles.
- No recipe authoring UI or image generation.
- No nutritional calculation beyond what is stated in source data.
- No live web scraping of recipe sites (the collection is provided as local files).
- No mobile app. A simple web UI or CLI is sufficient.

---

## 2. Users and Use Cases

**Primary user:** A home cook who has a collection of recipes (e.g., exported files or a scraped set) and wants to find what to cook.

| ID | Use case | Example |
|----|----------|---------|
| UC-1 | Ingredient-based search | "I have eggs, spinach, and feta. What can I make?" |
| UC-2 | Dietary-constrained search | "Vegan dinner ideas without nuts." |
| UC-3 | Exclusion search | "Pasta recipes with no dairy." |
| UC-4 | Attribute filter + semantic query | "Quick (under 20 min) Indian lentil dishes." |
| UC-5 | Recipe Q&A | "How long do I roast the chickpeas for this recipe?" |
| UC-6 | Substitution suggestion (grounded) | "I'm out of buttermilk, what can I use from the recipes?" |

---

## 3. Functional Requirements

### 3.1 Ingestion
- **FR-1:** Load recipes from a directory of source files. Supported input formats in v1: **JSON** (preferred) and **Markdown** with front matter. CSV is optional.
- **FR-2:** Each recipe must be normalized to a common schema (see Section 5).
- **FR-3:** Ingestion must be **idempotent**: re-running it updates changed recipes and does not duplicate unchanged ones (detect via content hash).
- **FR-4:** Invalid recipes (missing title or ingredients) are skipped and logged with the file name and reason; ingestion does not crash.
- **FR-5:** Ingredient names are normalized (lowercase, trimmed, singular form for common plurals, e.g., "tomatoes" → "tomato") using a small synonym map stored in a config file.
- **FR-6:** Dietary tags are derived from ingredients using a rules file (e.g., `chicken` → `contains: meat`, `not: vegetarian`). Tags can also be declared explicitly in the source recipe; explicit tags override derived ones only when they are more restrictive.

### 3.2 Retrieval
- **FR-7:** Support **hybrid retrieval**:
  1. Apply **structured filters** first (must-include ingredients, must-exclude ingredients, dietary tags, max cook time, cuisine, meal type).
  2. Run **semantic search** (embedding similarity) over the filtered candidates.
  3. Optionally run **keyword (BM25)** search and merge scores.
- **FR-8:** Filters are **hard constraints**. A candidate that fails any filter is never returned, regardless of semantic score.
- **FR-9:** Ingredient exclusion matches on normalized ingredient names *and* a configurable list of aliases (e.g., excluding `dairy` also excludes `milk`, `butter`, `cheese`, `yogurt`, `cream`).
- **FR-10:** Return the top *k* results (default 5, configurable), each with: title, match score, matched filters, missing optional ingredients, and source reference.
- **FR-11:** If no recipe satisfies all hard filters, the system says so explicitly. It must **not** relax constraints silently. It may offer to relax a named constraint if the user asks.

### 3.3 Query Understanding
- **FR-12:** Parse the user's natural-language query into a structured query object:
  ```json
  {
    "text": "quick lentil curry",
    "include_ingredients": ["lentil"],
    "exclude_ingredients": [],
    "dietary": ["vegan"],
    "max_minutes": 20,
    "cuisine": ["indian"],
    "meal_type": null
  }
  ```
- **FR-13:** Query parsing uses an LLM with a JSON-output prompt, followed by **schema validation**. If parsing fails, fall back to plain semantic search with a visible warning to the user.
- **FR-14:** The user can override or confirm parsed filters in the UI (show "Filters applied: vegan, ≤20 min" as chips the user can remove).

### 3.4 Answer Generation
- **FR-15:** Generate an answer using **only** the retrieved recipe context. The prompt instructs the model to say "not in the collection" when the context does not answer the question.
- **FR-16:** Every recipe mentioned in an answer must be cited by title and recipe ID.
- **FR-17:** The answer must never include an ingredient that violates an active exclusion constraint. (Enforced by a post-generation check; see Section 7.3.)
- **FR-18:** Support multi-turn follow-ups within one session (e.g., "make the second one vegetarian" refers to prior results). Follow-up context is limited to the last 5 turns.

### 3.5 User Interface
- **FR-19:** **v1 interface:** a Streamlit web app (or Gradio) with:
  - A text box for the query.
  - Sidebar controls: dietary checkboxes (vegetarian, vegan, gluten-free, dairy-free, nut-free, halal, etc.), include/exclude ingredient inputs, max cook time slider, cuisine and meal type dropdowns.
  - A results panel showing recipe cards (title, time, ingredients, match explanation).
  - An answer panel with the generated response and citations.
- **FR-20:** A **CLI mode** (`python -m recipe_rag.cli "query"`) for scripting and testing, returning the same results as JSON with `--json`.

### 3.6 Administration
- **FR-21:** Command to rebuild the index: `python -m recipe_rag.ingest --source data/recipes --rebuild`.
- **FR-22:** Command to print index statistics (recipe count, ingredient vocabulary size, tag counts).

---

## 4. Non-Functional Requirements

| ID | Category | Requirement |
|----|----------|-------------|
| NFR-1 | Correctness | Zero false positives on hard filters: a recipe violating an active exclusion must never be returned. Verified by automated tests (Section 9). |
| NFR-2 | Latency | Retrieval (excluding LLM generation) completes in < 500 ms for a collection of 5,000 recipes on a typical laptop. |
| NFR-3 | Scale | Designed for 100 to 10,000 recipes. A local vector store is sufficient; no distributed infrastructure. |
| NFR-4 | Privacy | Recipe data stays local except for the text sent to the LLM API for query parsing and answer generation. Users are told this. No personal data is stored. |
| NFR-5 | Cost | Default LLM is a small, low-cost Claude model, configurable via environment variable. Typical query should cost well under one cent. |
| NFR-6 | Reproducibility | Index build is deterministic given the same input files and config. |
| NFR-7 | Configuration | No hard-coded API keys. Secrets come from a `.env` file that is git-ignored. |
| NFR-8 | Maintainability | Modules are separated by responsibility (ingest, normalize, filter, retrieve, generate, UI). Each has unit tests. |
| NFR-9 | Observability | Structured logs for each query: parsed filters, number of candidates before/after filters, top scores, LLM latency and token counts. |
| NFR-10 | Portability | Runs on Windows 10/11 with Python 3.11+. |

---

## 5. Data Specification

### 5.1 Recipe Schema (normalized)

```json
{
  "id": "rcp_0001",
  "title": "Lemon Garlic Chicken with Rice",
  "source_file": "data/recipes/lemon_chicken.json",
  "content_hash": "sha256:…",
  "cuisine": "mediterranean",
  "meal_type": "dinner",
  "servings": 4,
  "prep_minutes": 10,
  "cook_minutes": 25,
  "total_minutes": 35,
  "ingredients": [
    {"raw": "2 chicken thighs, bone-in", "name": "chicken thigh", "quantity": 2, "unit": "piece", "optional": false},
    {"raw": "1 cup jasmine rice", "name": "rice", "quantity": 1, "unit": "cup", "optional": false},
    {"raw": "fresh parsley to garnish", "name": "parsley", "quantity": null, "unit": null, "optional": true}
  ],
  "ingredient_names": ["chicken thigh", "rice", "parsley", "garlic", "lemon"],
  "dietary_tags": ["gluten-free", "dairy-free", "nut-free"],
  "allergen_tags": [],
  "instructions": ["Step 1 …", "Step 2 …"],
  "notes": "",
  "tags": ["one-pan", "weeknight"]
}
```

**Required fields:** `id`, `title`, `ingredients` (≥1 entry with `name`), `instructions` (≥1 step).
**Optional fields:** everything else. Missing times produce `null`, not `0`, and are excluded from the time filter rather than treated as "quick".

### 5.2 Controlled Vocabularies

| Field | Allowed values (v1) |
|-------|---------------------|
| `dietary_tags` | vegetarian, vegan, pescatarian, gluten-free, dairy-free, nut-free, egg-free, soy-free, halal, kosher |
| `allergen_tags` | peanut, tree-nut, milk, egg, wheat, soy, fish, shellfish, sesame |
| `meal_type` | breakfast, lunch, dinner, snack, dessert, drink |
| `cuisine` | free text, normalized to lowercase; a synonym map is applied |

### 5.3 Configuration Files

| File | Purpose |
|------|---------|
| `config/settings.yaml` | Model names, top-k, chunk size, index paths, retrieval weights |
| `config/ingredient_synonyms.yaml` | `tomatoes: tomato`, `scallion: green onion`, etc. |
| `config/dietary_rules.yaml` | Ingredient → forbidden-for diet mapping (e.g., `milk: [vegan, dairy-free]`) |
| `config/exclusion_aliases.yaml` | Group aliases (e.g., `dairy: [milk, butter, cheese, yogurt, cream, ghee]`) |
| `.env` | `ANTHROPIC_API_KEY`, optional model overrides. **Not committed.** |

### 5.4 Source Data
- Place source recipes in `data/recipes/`. This folder is not committed if it contains copyrighted material; a `data/recipes/sample/` folder with ~20 original sample recipes is committed for testing.

---

## 6. Architecture

### 6.1 Component Diagram

```
          ┌────────────────────────────┐
          │  Streamlit UI / CLI        │
          └──────────────┬─────────────┘
                         │ user query
                         ▼
          ┌────────────────────────────┐
          │  Query Parser (LLM + JSON) │──► structured filters
          └──────────────┬─────────────┘
                         ▼
          ┌────────────────────────────┐
          │  Hybrid Retriever          │
          │  1. Hard filters (metadata)│
          │  2. Vector search (Chroma) │
          │  3. Optional BM25 merge    │
          └──────────────┬─────────────┘
                         │ top-k recipes
                         ▼
          ┌────────────────────────────┐
          │  Answer Generator (Claude) │
          │  + Constraint Verifier     │
          └──────────────┬─────────────┘
                         ▼
                 Answer + citations
```

### 6.2 Ingestion Pipeline

```
data/recipes/*.json|*.md
   → loader (parse files)
   → validator (required fields)
   → normalizer (ingredient names, synonyms, units)
   → tagger (derive dietary/allergen tags from rules)
   → chunker (one chunk per recipe; long recipes split by section)
   → embedder (sentence-transformers, local)
   → store: SQLite (recipes + metadata) + Chroma (vectors)
```

### 6.3 Proposed Tech Stack

| Concern | Choice | Reason |
|---------|--------|--------|
| Language | Python 3.11+ | Beginner-friendly, rich RAG ecosystem |
| Metadata store | SQLite (`sqlite3` stdlib) | Exact filtering on ingredients, tags, and time; no server |
| Vector store | ChromaDB (persistent local) | Simple local vector search |
| Embeddings | `sentence-transformers/all-MiniLM-L6-v2` (local) | Free, offline, good for short recipe text |
| Keyword search | `rank_bm25` (optional) | Helps exact ingredient-name matches |
| LLM | Claude via Anthropic API (default: `claude-haiku-5-5`; configurable) | Low cost, strong instruction following for JSON and grounded answers |
| UI | Streamlit | Fast to build, no frontend code required |
| Config | YAML + `python-dotenv` | Human-editable rules |
| Testing | `pytest` | Standard, easy to read |

### 6.4 Proposed Repository Layout

```
Recipe_Book/
├── SPECIFICATION.md
├── README.md
├── requirements.txt
├── .env.example
├── .gitignore
├── config/
│   ├── settings.yaml
│   ├── ingredient_synonyms.yaml
│   ├── dietary_rules.yaml
│   └── exclusion_aliases.yaml
├── data/
│   ├── recipes/            # user's recipes (git-ignored)
│   └── recipes/sample/     # sample recipes (committed)
├── recipe_rag/
│   ├── __init__.py
│   ├── models.py           # dataclasses / pydantic schema
│   ├── config.py           # loads YAML + .env
│   ├── ingest/
│   │   ├── loaders.py      # JSON / Markdown readers
│   │   ├── normalize.py    # ingredient normalization
│   │   ├── tagger.py       # dietary / allergen derivation
│   │   └── indexer.py      # SQLite + Chroma writes
│   ├── query/
│   │   ├── parser.py       # LLM → structured query
│   │   └── filters.py      # hard-filter logic (pure functions)
│   ├── retrieval/
│   │   ├── hybrid.py       # orchestration
│   │   ├── vector.py
│   │   └── keyword.py
│   ├── generation/
│   │   ├── answer.py       # prompt + Claude call
│   │   └── verifier.py     # post-check for forbidden ingredients
│   ├── cli.py
│   └── app.py              # Streamlit UI
└── tests/
    ├── test_normalize.py
    ├── test_tagger.py
    ├── test_filters.py     # critical: hard-constraint tests
    ├── test_parser.py      # schema validation with mocked LLM
    ├── test_verifier.py
    └── test_end_to_end.py  # sample data, mocked LLM
```

---

## 7. Detailed Design

### 7.1 Hard-Filter Logic
Filters are pure functions with no LLM or vector dependency, so they can be tested exhaustively.

```
filter(candidates, query):
  for recipe in candidates:
    if any(ing in recipe.ingredient_names for ing in expand(query.exclude_ingredients)): reject
    if not all(ing in recipe.ingredient_names for ing in query.include_ingredients): reject
    if any(d not in recipe.dietary_tags for d in query.dietary): reject
    if query.max_minutes and (recipe.total_minutes is None or recipe.total_minutes > query.max_minutes): reject
    if query.cuisine and recipe.cuisine not in query.cuisine: reject
    if query.meal_type and recipe.meal_type != query.meal_type: reject
    keep(recipe)
```

Rules:
- `expand()` applies exclusion aliases (`dairy` → its member list).
- Ingredient matching uses **normalized names only**, never raw text, to avoid "no onion" matching "onion powder" incorrectly. Known compound cases are listed in `config/ingredient_synonyms.yaml`.
- Missing data on a constraint field causes rejection for that constraint (fail closed), with the reason recorded.

### 7.2 Hybrid Retrieval
1. Run hard filters on SQLite → candidate IDs `C`.
2. If `|C| == 0`, return "no matches" (FR-11).
3. If `|C| ≤ k`, return all candidates ranked by semantic score.
4. Otherwise, query Chroma restricted to IDs in `C` → top-N vector hits.
5. Optionally merge with BM25 using Reciprocal Rank Fusion: `score = Σ 1/(60 + rank)`.
6. Return top-k with `matched_filters` and `missing_optional_ingredients` attached.

### 7.3 Constraint Verifier (post-generation)
After the LLM produces an answer:
1. Extract ingredient mentions from the answer using the same normalizer.
2. Check each mentioned recipe's ingredient list against the active exclusions.
3. If a violation is found, either regenerate once with a stricter instruction, or append a visible warning. The response must never silently pass a violation.

### 7.4 Query Parser Prompt (outline)
- System prompt defines the JSON schema, the controlled vocabularies, and "return null for unspecified fields; never invent constraints".
- Output is parsed with `json.loads` and validated with a Pydantic model.
- On validation failure: one retry with the error message, then fallback to `text`-only search with a UI warning.

### 7.5 Answer Prompt (outline)
- Provide the retrieved recipes as numbered context blocks with IDs.
- Instruct: answer only from context; cite as `[rcp_0001]`; state when the collection lacks the answer; do not add ingredients not listed in the context without marking them as suggestions.

---

## 8. Error Handling

| Scenario | Behavior |
|----------|----------|
| Malformed recipe file | Skip, log warning with file path, continue |
| Missing `ANTHROPIC_API_KEY` | Start the app with retrieval-only mode and a clear banner; LLM features disabled |
| LLM API timeout / rate limit | Retry 2× with exponential backoff; then show retrieved recipes without generated answer |
| LLM returns invalid JSON (parser) | Retry once; then fall back to semantic-only search with a warning |
| No candidates after hard filters | Show "No recipes match: [list of constraints]" with suggestions to remove one |
| Index missing or stale | Prompt user to run the ingest command; UI does not crash |
| Embedding model not downloaded | Download on first run; show progress; offline failure message if unavailable |

---

## 9. Testing Strategy

### 9.1 Unit Tests
- **Normalization:** synonyms, plurals, casing, whitespace, units.
- **Tagger:** each rule in `dietary_rules.yaml` produces the expected tags; explicit tags are respected.
- **Filters (critical):** for each constraint type, a recipe violating it is never returned; boundary cases (`total_minutes` exactly equal to max, `null` time, empty ingredient list).
- **Exclusion aliases:** excluding `dairy` removes recipes with `butter`, `milk`, `cheese`, etc.
- **Verifier:** detects forbidden ingredients in generated text; passes clean text.

### 9.2 Integration Tests
- Ingest the sample set, run 20 predefined queries with expected result sets, assert exact expected recipe IDs for hard-filter cases.
- Use a **mocked LLM** for parser and generator tests, so tests run offline and deterministically.

### 9.3 Evaluation Set
- Maintain `tests/eval/queries.yaml` with ≥50 labeled queries (query → expected must-include/must-exclude recipe IDs).
- Report: **constraint violation rate (must be 0%)**, recall@5, and answer citation accuracy.
- Run the eval manually before each release; optionally with a live LLM.

### 9.4 Manual Acceptance Checklist
- [ ] Ingest runs on sample data without errors.
- [ ] "vegan, no nuts, under 30 min" returns only qualifying recipes.
- [ ] Exclusion of "dairy" removes all recipes with milk-based ingredients.
- [ ] An impossible query returns "no matches" and does not invent recipes.
- [ ] Answers cite recipe IDs.
- [ ] Removing the API key still allows filtered search.

---

## 10. Milestones

| Phase | Deliverable | Exit criteria |
|-------|-------------|---------------|
| M0 — Setup | Repo layout, `requirements.txt`, `.gitignore`, `.env.example`, sample data (20 recipes) | `pip install -r requirements.txt` succeeds |
| M1 — Ingestion | Loaders, normalizer, tagger, SQLite + Chroma indexer, `ingest` CLI | Sample set ingests; `stats` command shows counts |
| M2 — Filters & retrieval | Hard filters, vector search, hybrid merge, unit tests for filters | All filter tests pass; NFR-1 verified |
| M3 — Query parser | LLM parser with schema validation and fallback | Parser tests pass with mocked LLM; live smoke test passes |
| M4 — Generation & verifier | Grounded answer generation, citations, constraint verifier | Verifier catches seeded violations in tests |
| M5 — UI & CLI | Streamlit app with filter sidebar, CLI with `--json` | Acceptance checklist (Section 9.4) passes |
| M6 — Evaluation & polish | 50-query eval set, README with setup and usage, logging | Violation rate 0%; README instructions verified on a clean machine |

---

## 11. Risks and Mitigations

| Risk | Impact | Mitigation |
|------|--------|------------|
| LLM invents ingredients or recipes | Wrong or unsafe advice (esp. allergies) | Context-only prompt, citations, verifier (7.3), explicit disclaimer for allergies |
| Ingredient normalization misses variants ("GF flour" vs "gluten-free flour") | False negatives or false positives on filters | Synonym map, tests, and fail-closed rule for exclusions |
| Dietary tags wrong because derivation rules are incomplete | Unsafe for allergies | Explicit tags from sources take priority; show tag source in UI; treat tags as "check the label" guidance |
| Embedding model download on first run | Slow first start | Document it; pre-download step in setup |
| API cost growth | Unexpected bills | Small default model, response length cap, usage logging |
| Copyright of scraped recipes | Legal | Only use user-owned or sample data in repo; recipes are git-ignored |

**Safety note:** This tool is an informational aid. For medical or severe allergy needs, the user must verify ingredients on the product label and with their physician. The UI displays this note.

---

## 12. Open Questions (to confirm before build)

1. **Recipe source:** Do you already have a recipe collection (format and approximate size), or should we start with the sample set only?
2. **LLM provider:** Use the Anthropic API (Claude) as proposed, or do you prefer a free local model (e.g., via Ollama) to avoid API costs?
3. **Interface:** Is Streamlit web UI acceptable for v1, or do you want CLI only?
4. **Dietary scope:** Which diets and allergens must be supported in v1? (The list in 5.2 is a starting point.)
5. **Language:** English only, or should queries and recipes support other languages?

Until these are answered, the spec assumes: a sample recipe set, Anthropic API, Streamlit UI, English only, and the diets/allergens listed in Section 5.2.

---

## Appendix A — Example Interactions

**Query:** "Quick vegan dinner with chickpeas, no nuts"
- Parsed filters: `include: [chickpea]`, `dietary: [vegan]`, `exclude: [tree-nut]`, `max_minutes: 30`, `meal_type: dinner`
- Result: 3 recipes match; answer cites `[rcp_0004]`, `[rcp_0011]`, `[rcp_0017]`.

**Query:** "Something with no dairy and no eggs for breakfast"
- Parsed filters: `exclude: [dairy, egg]`, `meal_type: breakfast`
- Result: 0 hard matches → "No breakfast recipes in the collection are dairy-free and egg-free. Would you like me to drop the egg constraint?"

---

## Appendix B — Glossary

- **RAG:** Retrieval-Augmented Generation. The LLM answers using text retrieved from our own data.
- **Hard filter:** A condition a recipe must satisfy to be considered at all.
- **Embedding:** A numeric vector representing the meaning of text; similar meanings yield nearby vectors.
- **Hybrid retrieval:** Combining metadata filtering, semantic search, and keyword search.
- **Fail closed:** When data needed to check a constraint is missing, the recipe is rejected.
