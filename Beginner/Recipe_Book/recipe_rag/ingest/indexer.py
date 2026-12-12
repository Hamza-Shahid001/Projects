"""Index storage (section 6.2): SQLite holds recipes and metadata, Chroma holds the vectors."""

from __future__ import annotations

import sqlite3
from collections.abc import Sequence
from contextlib import closing
from pathlib import Path
from typing import Any

import chromadb

from recipe_rag.models import Recipe

COLLECTION = "recipes"

SCHEMA = """
CREATE TABLE IF NOT EXISTS recipes (
    id TEXT PRIMARY KEY,
    title TEXT NOT NULL,
    source_file TEXT NOT NULL,
    content_hash TEXT NOT NULL,
    cuisine TEXT,
    meal_type TEXT,
    servings INTEGER,
    prep_minutes INTEGER,
    cook_minutes INTEGER,
    total_minutes INTEGER,
    instructions TEXT NOT NULL,
    notes TEXT NOT NULL DEFAULT ''
);
CREATE TABLE IF NOT EXISTS ingredients (
    recipe_id TEXT NOT NULL,
    position INTEGER NOT NULL,
    raw TEXT NOT NULL,
    name TEXT NOT NULL,
    quantity REAL,
    unit TEXT,
    optional INTEGER NOT NULL,
    PRIMARY KEY (recipe_id, position)
);
CREATE INDEX IF NOT EXISTS idx_ingredients_name ON ingredients(name);
CREATE TABLE IF NOT EXISTS tags (
    recipe_id TEXT NOT NULL,
    kind TEXT NOT NULL,
    value TEXT NOT NULL,
    PRIMARY KEY (recipe_id, kind, value)
);
CREATE INDEX IF NOT EXISTS idx_tags_kind_value ON tags(kind, value);
"""


class IndexStore:
    def __init__(self, sqlite_path: Path, chroma_dir: Path) -> None:
        self.sqlite_path = sqlite_path
        self.chroma_dir = chroma_dir
        self._collection: Any = None

    # ----- setup -------------------------------------------------------------
    def exists(self) -> bool:
        return self.sqlite_path.exists()

    def init(self) -> None:
        self.sqlite_path.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(self.sqlite_path)) as conn, conn:
            conn.executescript(SCHEMA)
        self._chroma()

    def reset(self) -> None:
        """Delete all recipes and vectors (used by --rebuild)."""
        if self.chroma_dir.exists():
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            names = {c.name for c in client.list_collections()}
            if COLLECTION in names:
                client.delete_collection(COLLECTION)
        self._collection = None
        if self.sqlite_path.exists():
            self.sqlite_path.unlink()

    def _chroma(self) -> Any:
        if self._collection is None:
            self.chroma_dir.mkdir(parents=True, exist_ok=True)
            client = chromadb.PersistentClient(path=str(self.chroma_dir))
            self._collection = client.get_or_create_collection(
                COLLECTION, metadata={"hnsw:space": "cosine"}
            )
        return self._collection

    # ----- reads -------------------------------------------------------------
    def existing_hashes(self) -> dict[str, str]:
        if not self.exists():
            return {}
        with closing(sqlite3.connect(self.sqlite_path)) as conn:
            return dict(conn.execute("SELECT id, content_hash FROM recipes"))

    def stats(self) -> dict[str, Any]:
        with closing(sqlite3.connect(self.sqlite_path)) as conn:
            recipes = conn.execute("SELECT COUNT(*) FROM recipes").fetchone()[0]
            vocabulary = conn.execute("SELECT COUNT(DISTINCT name) FROM ingredients").fetchone()[0]
            rows = conn.execute(
                "SELECT kind, value, COUNT(*) FROM tags GROUP BY kind, value ORDER BY kind, value"
            ).fetchall()
        tags: dict[str, dict[str, int]] = {}
        for kind, value, count in rows:
            tags.setdefault(kind, {})[value] = count
        return {
            "recipes": recipes,
            "ingredient_vocabulary": vocabulary,
            "tags": tags,
            "vectors": self._chroma().count(),
        }

    def fetch_vectors(self, recipe_ids: Sequence[str]) -> dict[str, tuple[list[float], str]]:
        """Stored (embedding, document) for each ID that exists in Chroma."""
        collection = self._chroma()
        ids = list(recipe_ids)
        found: dict[str, tuple[list[float], str]] = {}
        for start in range(0, len(ids), 500):
            chunk = ids[start:start + 500]
            got = collection.get(ids=chunk, include=["embeddings", "documents"])
            for rid, embedding, document in zip(got["ids"], got["embeddings"], got["documents"]):
                found[rid] = ([float(x) for x in embedding], document)
        return found

    # ----- writes ------------------------------------------------------------
    def upsert(self, recipe: Recipe, vector: Sequence[float], document: str) -> None:
        """Insert or replace one recipe in SQLite and Chroma."""
        with closing(sqlite3.connect(self.sqlite_path)) as conn, conn:
            self._delete_rows(conn, [recipe.id])
            conn.execute(
                "INSERT INTO recipes (id, title, source_file, content_hash, cuisine, meal_type, "
                "servings, prep_minutes, cook_minutes, total_minutes, instructions, notes) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
                (
                    recipe.id, recipe.title, recipe.source_file, recipe.content_hash,
                    recipe.cuisine, recipe.meal_type, recipe.servings, recipe.prep_minutes,
                    recipe.cook_minutes, recipe.total_minutes, "\n".join(recipe.instructions),
                    recipe.notes,
                ),
            )
            conn.executemany(
                "INSERT INTO ingredients VALUES (?, ?, ?, ?, ?, ?, ?)",
                [
                    (recipe.id, i, ing.raw, ing.name, ing.quantity, ing.unit, int(ing.optional))
                    for i, ing in enumerate(recipe.ingredients)
                ],
            )
            conn.executemany(
                "INSERT INTO tags VALUES (?, ?, ?)",
                [(recipe.id, kind, value) for kind, values in (
                    ("dietary", recipe.dietary_tags),
                    ("allergen", recipe.allergen_tags),
                    ("contains", recipe.contains_tags),
                    ("tag", recipe.tags),
                ) for value in values],
            )
        self._chroma().upsert(
            ids=[recipe.id],
            embeddings=[list(vector)],
            documents=[document],
            metadatas=[{
                "source_file": recipe.source_file,
                "cuisine": recipe.cuisine or "",
                "meal_type": recipe.meal_type or "",
            }],
        )

    def delete(self, recipe_ids: Sequence[str]) -> None:
        if not recipe_ids:
            return
        with closing(sqlite3.connect(self.sqlite_path)) as conn, conn:
            self._delete_rows(conn, recipe_ids)
        self._chroma().delete(ids=list(recipe_ids))

    @staticmethod
    def _delete_rows(conn: sqlite3.Connection, recipe_ids: Sequence[str]) -> None:
        params = [(rid,) for rid in recipe_ids]
        for table in ("tags", "ingredients", "recipes"):
            column = "id" if table == "recipes" else "recipe_id"
            conn.executemany(f"DELETE FROM {table} WHERE {column} = ?", params)
