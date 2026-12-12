"""Citation check tests (FR-16). Hits are built by hand so each rule is tested on its own."""

from recipe_rag.query.citations import check_citations
from recipe_rag.retrieval.hybrid import Hit


def hit(rid: str, title: str) -> Hit:
    return Hit(recipe_id=rid, title=title, score=1.0, semantic_score=None, keyword_score=None,
               source_file="x.json", total_minutes=20)


LEMON = hit("rcp_0001", "Lemon Chicken Rice")
LENTIL = hit("rcp_0002", "Red Lentil Dal")
HITS = [LEMON, LENTIL]


def test_title_and_id_together_pass():
    report = check_citations("Try Lemon Chicken Rice [rcp_0001] for dinner.", HITS)
    assert report.ok, report.problems
    assert report.cited_ids == ["rcp_0001"]
    assert report.mentioned_titles == ["Lemon Chicken Rice"]


def test_answer_that_cites_nothing_passes():
    report = check_citations("Not in the collection.", HITS)
    assert report.ok and report.cited_ids == [] and report.mentioned_titles == []


def test_unknown_id_is_reported():
    report = check_citations("Use rcp_9999 for this.", HITS)
    assert not report.ok
    assert "cites unknown recipe ID rcp_9999" in report.problems


def test_a_title_without_its_id_is_reported():
    report = check_citations("Lemon Chicken Rice is a good choice.", HITS)
    assert not report.ok
    assert "mentions 'Lemon Chicken Rice' without its ID rcp_0001" in report.problems


def test_an_id_without_its_title_is_reported():
    report = check_citations("See [rcp_0002] for the details.", HITS)
    assert not report.ok
    assert "cites rcp_0002 without its title 'Red Lentil Dal'" in report.problems


def test_title_match_ignores_case_and_extra_spaces():
    report = check_citations("lemon   chicken rice [rcp_0001]", HITS)
    assert report.ok, report.problems


def test_title_inside_a_longer_word_does_not_count():
    # "Dal" must not match "Dalmatian"
    report = check_citations("A Dalmatian of soups [rcp_0002]", [hit("rcp_0002", "Dal")])
    assert report.mentioned_titles == []  # the title was not really mentioned
    assert "cites rcp_0002 without its title 'Dal'" in report.problems  # so rule 3 applies


def test_every_mentioned_recipe_must_be_fully_cited():
    answer = "Start with Lemon Chicken Rice [rcp_0001]. Red Lentil Dal is also fine."
    report = check_citations(answer, HITS)
    assert not report.ok
    assert problems_mention(report, "Red Lentil Dal", "rcp_0002")


def problems_mention(report, title, rid):
    return any(title in p and rid in p for p in report.problems)
