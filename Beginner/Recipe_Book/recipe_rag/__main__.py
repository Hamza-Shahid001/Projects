"""Allows `python -m recipe_rag` to print the version as a smoke check (CLI arrives in M5)."""

from recipe_rag import __version__


def main() -> None:
    print(f"recipe_rag {__version__}")


if __name__ == "__main__":
    main()
