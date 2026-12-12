"""Command line for ingestion (FR-21, FR-22).

    python -m recipe_rag.ingest                  # add new and changed recipes
    python -m recipe_rag.ingest --rebuild        # delete the index and rebuild from scratch
    python -m recipe_rag.ingest --source DIR     # use another folder (relative paths start at the project root)
    python -m recipe_rag.ingest --stats          # print index statistics only
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path
from typing import Any

from recipe_rag.config import ROOT, load_settings
from recipe_rag.ingest.indexer import IndexStore
from recipe_rag.ingest.pipeline import IngestReport, make_sentence_transformer_embedder, run_ingest


def print_report(report: IngestReport) -> None:
    print(f"Files scanned: {report.files_scanned}")
    print(f"Added: {len(report.added)}  Updated: {len(report.updated)}  "
          f"Unchanged: {len(report.unchanged)}  Removed: {len(report.removed)}  Skipped: {len(report.skipped)}")
    for where, reason in report.skipped:
        print(f"  SKIPPED {where}: {reason}")
    for note in report.tag_notes:
        print(f"  NOTE {note}")


def print_stats(stats: dict[str, Any]) -> None:
    print(f"Recipes: {stats['recipes']}")
    print(f"Vectors: {stats['vectors']}")
    print(f"Ingredient vocabulary: {stats['ingredient_vocabulary']}")
    for kind, counts in stats["tags"].items():
        summary = ", ".join(f"{value}={count}" for value, count in counts.items())
        print(f"Tags ({kind}): {summary or 'none'}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m recipe_rag.ingest", description="Build or update the recipe index.")
    parser.add_argument("--source", help="folder of recipe files (default: paths.source_dir in config/settings.yaml)")
    parser.add_argument("--rebuild", action="store_true", help="delete the index and rebuild from scratch")
    parser.add_argument("--stats", action="store_true", help="print index statistics and exit")
    args = parser.parse_args(argv)

    paths = load_settings()["paths"]
    store = IndexStore(ROOT / paths["sqlite_path"], ROOT / paths["chroma_dir"])

    if args.stats:
        if not store.exists():
            print("No index yet. Run: python -m recipe_rag.ingest")
            return 1
        print_stats(store.stats())
        return 0

    source = Path(args.source) if args.source else Path(paths["source_dir"])
    if not source.is_absolute():
        source = ROOT / source
    if not source.is_dir():
        print(f"Source folder not found: {source}")
        return 1

    embed = make_sentence_transformer_embedder(load_settings()["embeddings"]["model"])
    report = run_ingest(source, store, embed, rebuild=args.rebuild)
    print_report(report)
    print_stats(store.stats())
    return 0


if __name__ == "__main__":
    sys.exit(main())
