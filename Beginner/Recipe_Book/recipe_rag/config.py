"""Loads YAML config files and the .env file (NFR-7: secrets come from .env, never from code)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import yaml
from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent.parent
CONFIG_DIR = ROOT / "config"

load_dotenv(ROOT / ".env")  # does nothing if the file is missing


def load_yaml(name: str) -> dict[str, Any]:
    """Read a file from config/ and return its top-level mapping (empty dict if the file is empty)."""
    with (CONFIG_DIR / name).open(encoding="utf-8") as handle:
        return yaml.safe_load(handle) or {}


def load_settings() -> dict[str, Any]:
    return load_yaml("settings.yaml")
