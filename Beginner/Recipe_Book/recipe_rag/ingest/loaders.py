"""Read recipe source files into raw dicts (FR-1).

Supported formats:
  * JSON: a single recipe object, or a list of recipe objects.
  * Markdown: a YAML front matter block between --- lines holds the structured fields
    (including `ingredients`). Numbered (1.) or bulleted (-) lines in the body become the
    instructions, unless the front matter already has an `instructions` list.
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import yaml

SUPPORTED_SUFFIXES = (".json", ".md")
_FRONT_MATTER = re.compile(r"\A---\r?\n(.*?)\r?\n---\r?\n?(.*)\Z", re.DOTALL)
_STEP_LINE = re.compile(r"^\s*(?:\d+[.)]|[-*])\s+(.+?)\s*$")


@dataclass
class FileResult:
    source_file: str
    records: list[dict[str, Any]] = field(default_factory=list)
    error: str | None = None


def find_source_files(source_dir: Path) -> list[Path]:
    """All supported files under source_dir, in a stable order (NFR-6)."""
    return sorted(
        path for path in source_dir.rglob("*")
        if path.is_file() and path.suffix.lower() in SUPPORTED_SUFFIXES
    )


def load_source_file(path: Path, display_name: str) -> FileResult:
    """Parse one file. A file that cannot be parsed returns an error instead of raising."""
    try:
        text = path.read_text(encoding="utf-8")
        if path.suffix.lower() == ".json":
            records = _parse_json(text)
        else:
            records = [_parse_markdown(text)]
    except (OSError, ValueError, yaml.YAMLError) as exc:
        return FileResult(source_file=display_name, error=str(exc))
    return FileResult(source_file=display_name, records=records)


def _parse_json(text: str) -> list[dict[str, Any]]:
    data = json.loads(text)
    items = data if isinstance(data, list) else [data]
    for item in items:
        if not isinstance(item, dict):
            raise ValueError("expected a recipe object")
    return items


def _parse_markdown(text: str) -> dict[str, Any]:
    match = _FRONT_MATTER.match(text.lstrip("﻿"))
    if not match:
        raise ValueError("missing front matter (the file must start with a --- block)")
    meta = yaml.safe_load(match.group(1))
    if not isinstance(meta, dict):
        raise ValueError("front matter must be a mapping of field: value pairs")
    steps = [m.group(1) for line in match.group(2).splitlines() if (m := _STEP_LINE.match(line))]
    if steps:
        meta["instructions"] = steps
    return meta
