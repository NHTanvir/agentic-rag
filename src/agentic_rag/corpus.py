"""Load text files and search them with BM25. Everything stays in memory."""

import math
import re
from collections import Counter, defaultdict
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path

SUFFIXES = {".md", ".rst", ".txt"}
_WORD = re.compile(r"\w+")
_K1, _B = 1.5, 0.75  # the usual BM25 settings


def words(text: str) -> list[str]:
    return _WORD.findall(text.casefold())


@dataclass(frozen=True)
class Passage:
    path: str
    start: int  # first line, counted from 1
    end: int  # last line, included
    text: str


def split(path: str, lines: list[str], max_chars: int = 1200) -> list[Passage]:
    """Cut at headings, and at blank lines once a passage is long enough."""
    passages: list[Passage] = []
    start, size, fenced = 0, 0, False

    def close(end: int) -> None:
        first, last = start, end
        while first < last and not lines[first].strip():
            first += 1
        while last > first and not lines[last - 1].strip():
            last -= 1
        if first < last:
            passages.append(Passage(path, first + 1, last, "\n".join(lines[first:last])))

    for number, line in enumerate(lines):
        heading = not fenced and re.match(r"#{1,6}\s", line)
        full = size >= max_chars and not line.strip()
        if number > start and (heading or full or size >= 4 * max_chars):
            close(number)
            start, size = number, 0
        if line.lstrip().startswith("```"):
            fenced = not fenced
        size += len(line) + 1
    close(len(lines))
    return passages


class Corpus:
    def __init__(self, files: Mapping[str, str]) -> None:
        self.files = {path: text.splitlines() for path, text in sorted(files.items())}
        self.passages = [p for path, lines in self.files.items() for p in split(path, lines)]
        # the file name helps: "refunds.md" should match "refunds"
        counts = [Counter(words(f"{p.path} {p.text}")) for p in self.passages]
        self._lengths = [count.total() for count in counts]
        self._average = sum(self._lengths) / len(counts) if counts else 0.0
        self._postings: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for number, count in enumerate(counts):
            for word, times in count.items():
                self._postings[word].append((number, times))

    @classmethod
    def from_folder(cls, folder: str | Path) -> "Corpus":
        root = Path(folder)
        if not root.is_dir():
            raise ValueError(f"not a folder: {folder}")
        files = {}
        for path in root.rglob("*"):
            name = path.relative_to(root)
            if path.suffix.lower() in SUFFIXES and path.is_file() and not any(p.startswith(".") for p in name.parts):
                files[name.as_posix()] = path.read_text("utf-8", errors="replace")
        if not files:
            raise ValueError(f"no {', '.join(sorted(SUFFIXES))} files in {folder}")
        return cls(files)

    def search(self, query: str, limit: int = 5) -> list[Passage]:
        """Return the best passages. Passages without any query word are left out."""
        scores: dict[int, float] = defaultdict(float)
        for word in set(words(query)):
            found = self._postings.get(word, [])
            rarity = math.log(1 + (len(self.passages) - len(found) + 0.5) / (len(found) + 0.5))
            for number, times in found:
                length = 1 - _B + _B * self._lengths[number] / self._average
                scores[number] += rarity * times * (_K1 + 1) / (times + _K1 * length)
        best = sorted(scores, key=lambda number: (-scores[number], number))
        return [self.passages[number] for number in best[:limit]]

    def read(self, path: str, start: int, end: int) -> Passage:
        """Return lines ``start`` to ``end``. Only loaded files can be read."""
        if path not in self.files:
            raise ValueError(f"no such file: {path}")
        lines = self.files[path]
        if not 1 <= start <= end or start > len(lines):
            raise ValueError(f"{path} has lines 1 to {len(lines)}")
        end = min(end, len(lines))
        return Passage(path, start, end, "\n".join(lines[start - 1 : end]))
