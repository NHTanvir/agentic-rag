"""Command line: search the documents, or ask Claude about them."""

import argparse
import sys

from . import __version__
from .agent import Agent
from .claude import MODEL, Claude, ModelError
from .corpus import Corpus


def _search(args: argparse.Namespace, corpus: Corpus) -> int:
    found = corpus.search(args.query, args.limit)
    for passage in found:
        print(f"{passage.path}:{passage.start}-{passage.end}\n{passage.text}\n")
    return 0 if found else 1


def _ask(args: argparse.Namespace, corpus: Corpus) -> int:
    import anthropic

    try:
        answer = Agent(corpus, Claude(args.model, args.effort), args.max_steps).ask(args.question)
    except anthropic.AnthropicError as error:
        raise ModelError(str(error)) from error
    except TypeError as error:  # how the SDK reports missing credentials
        if "authentication" not in str(error):
            raise
        raise ModelError("no credentials, set ANTHROPIC_API_KEY") from error
    if args.trace:
        for step in answer.steps:
            detail = ", ".join(f"{key}={value!r}" for key, value in step.input.items())
            print(f"{'ok ' if step.ok else 'err'} {step.tool}({detail})", file=sys.stderr)
    print(answer.text)
    for citation in answer.citations:
        if not citation.seen:
            print(f"warning: Claude never saw {citation}", file=sys.stderr)
    if not answer.citations:
        print("warning: the answer has no citations", file=sys.stderr)
    return 0 if answer.verified else 1


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="agentic-rag", description=__doc__)
    parser.add_argument("--version", action="version", version=__version__)
    commands = parser.add_subparsers(dest="command", required=True)
    search = commands.add_parser("search", help="search the documents, no API key needed")
    search.add_argument("folder")
    search.add_argument("query")
    search.add_argument("--limit", type=int, default=5)
    ask = commands.add_parser("ask", help="let Claude search, read and answer (uses the Claude API)")
    ask.add_argument("folder")
    ask.add_argument("question")
    ask.add_argument("--max-steps", type=int, default=8, help="tool rounds before Claude must answer")
    ask.add_argument("--model", default=MODEL)
    ask.add_argument("--effort", default="medium", choices=["low", "medium", "high", "xhigh", "max"])
    ask.add_argument("--trace", action="store_true", help="show every search and read")
    args = parser.parse_args(argv)
    try:
        return (_search if args.command == "search" else _ask)(args, Corpus.from_folder(args.folder))
    except (OSError, ValueError, ModelError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
