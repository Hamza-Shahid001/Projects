import json

from recipe_rag.ingest.loaders import find_source_files, load_source_file

MARKDOWN = """---
id: rcp_md_1
title: Markdown Toast
meal_type: breakfast
ingredients:
  - name: bread
    raw: 2 slices bread
---

Some intro text that is not a step.

1. Toast the bread.
2. Butter it.
"""


def test_markdown_front_matter_and_numbered_steps(tmp_path):
    path = tmp_path / "toast.md"
    path.write_text(MARKDOWN, encoding="utf-8")
    result = load_source_file(path, "toast.md")
    assert result.error is None
    record = result.records[0]
    assert record["id"] == "rcp_md_1"
    assert record["ingredients"][0]["name"] == "bread"
    assert record["instructions"] == ["Toast the bread.", "Butter it."]


def test_markdown_without_front_matter_is_an_error(tmp_path):
    path = tmp_path / "bad.md"
    path.write_text("# Just a heading\n", encoding="utf-8")
    result = load_source_file(path, "bad.md")
    assert result.records == []
    assert "missing front matter" in result.error


def test_json_single_object_and_list_both_load(tmp_path):
    single = tmp_path / "one.json"
    single.write_text(json.dumps({"id": "a"}), encoding="utf-8")
    many = tmp_path / "many.json"
    many.write_text(json.dumps([{"id": "b"}, {"id": "c"}]), encoding="utf-8")
    assert len(load_source_file(single, "one.json").records) == 1
    assert len(load_source_file(many, "many.json").records) == 2


def test_broken_json_is_reported_not_raised(tmp_path):
    path = tmp_path / "broken.json"
    path.write_text("[{", encoding="utf-8")
    result = load_source_file(path, "broken.json")
    assert result.records == []
    assert result.error


def test_find_source_files_skips_unsupported_types(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "a.json").write_text("{}", encoding="utf-8")
    (tmp_path / "b.md").write_text("", encoding="utf-8")
    (tmp_path / "c.txt").write_text("", encoding="utf-8")
    names = [p.name for p in find_source_files(tmp_path)]
    assert names == ["b.md", "a.json"]  # sorted by full path: "b.md" < "sub/a.json"
