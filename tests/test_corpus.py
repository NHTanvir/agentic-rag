import contextlib
import io
import tempfile
import unittest
from pathlib import Path

from agentic_rag import Corpus
from agentic_rag.cli import main
from agentic_rag.corpus import split


class Split(unittest.TestCase):
    def test_headings_and_line_numbers(self):
        lines = ["intro", "", "# One", "a", "```", "# not a heading", "```", "", "## Two", "b"]
        found = [(p.start, p.end) for p in split("f.md", lines)]
        self.assertEqual(found, [(1, 1), (3, 7), (9, 10)])

    def test_long_text_loses_no_line(self):
        lines = [f"line {n} " + "x" * 40 if n % 7 else "" for n in range(1, 300)]
        passages = split("f.txt", lines)
        self.assertGreater(len(passages), 3)
        covered = [line for p in passages for line in p.text.splitlines() if line]
        self.assertEqual(covered, [line for line in lines if line])
        for p in passages:
            self.assertEqual(p.text.splitlines(), lines[p.start - 1 : p.end])

    def test_empty(self):
        self.assertEqual(split("f.md", []), [])
        self.assertEqual(split("f.md", ["", " "]), [])


class Search(unittest.TestCase):
    corpus = Corpus({
        "refunds.md": "# Refunds\nYou can return items within 30 days.",
        "shipping.md": "# Shipping\nWe ship items every day.\n\n# Prices\nShipping costs 5 EUR.",
        "cafe.txt": "Le CAFÉ est ouvert",
    })  # fmt: skip

    def test_best_first(self):
        self.assertEqual(self.corpus.search("shipping costs")[0].start, 4)
        self.assertEqual(self.corpus.search("refunds")[0].path, "refunds.md")
        self.assertEqual(self.corpus.search("café")[0].path, "cafe.txt")

    def test_no_match(self):
        self.assertEqual(self.corpus.search("zebra"), [])
        self.assertEqual(self.corpus.search(""), [])
        self.assertEqual(Corpus({}).search("x"), [])

    def test_read(self):
        self.assertEqual(self.corpus.read("refunds.md", 2, 99).end, 2)
        for path, start, end in (("../x", 1, 1), ("refunds.md", 0, 1), ("refunds.md", 3, 4), ("refunds.md", 2, 1)):
            with self.assertRaises(ValueError):
                self.corpus.read(path, start, end)


class Cli(unittest.TestCase):
    def test_search(self):
        with tempfile.TemporaryDirectory() as folder:
            Path(folder, ".hidden").mkdir()
            Path(folder, ".hidden/a.md").write_text("secret")
            out = io.StringIO()
            with contextlib.redirect_stdout(out), contextlib.redirect_stderr(out):
                self.assertEqual(main(["search", folder, "secret"]), 2)
                Path(folder, "a.md").write_text("hello")
                self.assertEqual(main(["search", folder, "secret"]), 1)
                self.assertEqual(main(["search", folder, "hello"]), 0)
            self.assertIn("a.md:1-1\nhello", out.getvalue())


if __name__ == "__main__":
    unittest.main()
