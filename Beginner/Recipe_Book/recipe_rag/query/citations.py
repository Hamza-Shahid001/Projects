"""Citation check (SPECIFICATION.md FR-16): every recipe an answer mentions is cited by title and recipe ID.

Rules, applied to the retrieved hits only:
  1. An ID cited in the answer must belong to a retrieved recipe.
  2. A retrieved recipe whose title appears in the answer must also have its ID in the answer.
  3. A retrieved recipe whose ID appears in the answer must also have its title in the answer.

This module only checks and reports. It does not rewrite the answer.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass, field

from recipe_rag.retrieval.hybrid import Hit

# Recipe IDs look like rcp_0001. Also accept any rcp_ token so a made-up ID is caught as "unknown".
CITED_ID = re.compile(r"\brcp_[A-Za-z0-9]+\b")


@dataclass
class CitationReport:
    ok: bool
    problems: list[str] = field(default_factory=list)
    cited_ids: list[str] = field(default_factory=list)  # in order of first appearance
    mentioned_titles: list[str] = field(default_factory=list)  # retrieved titles found in the answer


def _contains_phrase(text: str, phrase: str) -> bool:
    pattern = r"(?<![\w])" + r"\s+".join(re.escape(word) for word in phrase.split()) + r"(?![\w])"
    return re.search(pattern, text, re.IGNORECASE) is not None


def check_citations(answer: str, hits: Sequence[Hit]) -> CitationReport:
    known = {hit.recipe_id: hit for hit in hits}
    cited: list[str] = []
    for match in CITED_ID.finditer(answer):
        if match.group(0) not in cited:
            cited.append(match.group(0))

    problems: list[str] = []
    for rid in cited:
        if rid not in known:
            problems.append(f"cites unknown recipe ID {rid}")

    mentioned: list[str] = []
    for hit in hits:
        title_present = _contains_phrase(answer, hit.title)
        id_present = hit.recipe_id in cited
        if title_present:
            mentioned.append(hit.title)
        if title_present and not id_present:
            problems.append(f"mentions '{hit.title}' without its ID {hit.recipe_id}")
        if id_present and not title_present:
            problems.append(f"cites {hit.recipe_id} without its title '{hit.title}'")

    return CitationReport(ok=not problems, problems=problems, cited_ids=cited, mentioned_titles=mentioned)
