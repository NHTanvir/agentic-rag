"""Command line for agentic-rag."""

import argparse
import sys

from . import __version__
from .corpus import Corpus


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-rag", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="search the documents, no API key needed")
    search.add_argument("folder")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    args = parser.parse_args(argv)
    try:
        corpus = Corpus.from_folder(args.folder)
    except (OSError, ValueError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2
    found = corpus.search(args.query, args.limit)
    for passage in found:
        print(f"{passage.path}:{passage.start}-{passage.end}\n{passage.text}\n")
    return 0 if found else 1


if __name__ == "__main__":
    sys.exit(main())
