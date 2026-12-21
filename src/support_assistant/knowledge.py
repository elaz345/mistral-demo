"""Help-page search.

Help pages are Markdown files split into sections ("## ..."). Each section is embedded
once at start-up with mistral-embed and searched by cosine similarity. If embeddings are
unavailable, a simple keyword search is used instead so the assistant keeps working.
"""

from __future__ import annotations

import math
import re
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

Embedder = Callable[[list[str]], list[list[float]]]

_WORD = re.compile(r"[a-z0-9]+")
_STOPWORDS = frozenset(
    {
        "a", "an", "and", "are", "be", "can", "do", "does", "for", "from", "how", "i",
        "in", "is", "it", "my", "of", "on", "or", "the", "to", "what", "when", "where",
        "which", "who", "why", "will", "with", "you", "your",
    }
)  # fmt: skip


@dataclass(frozen=True)
class Passage:
    passage_id: str  # e.g. "branches#holiday-hours"
    page_title: str
    section_title: str
    text: str

    @property
    def label(self) -> str:
        return f"{self.page_title} › {self.section_title}"


@dataclass(frozen=True)
class SearchHit:
    passage: Passage
    score: float


def load_help_pages(folder: Path) -> list[Passage]:
    """Split every Markdown help page in the folder into one passage per section."""
    passages: list[Passage] = []
    for path in sorted(folder.glob("*.md")):
        passages.extend(_parse_page(path.stem, path.read_text(encoding="utf-8")))
    return passages


def _parse_page(page_id: str, markdown: str) -> list[Passage]:
    """Turn one page into passages: '# ' is the page title, each '## ' starts a section."""
    page_title = page_id.replace("_", " ").capitalize()
    sections: list[tuple[str, list[str]]] = []
    for raw_line in markdown.splitlines():
        line = raw_line.strip()
        if line.startswith("# "):
            page_title = line[2:].strip()
        elif line.startswith("## "):
            sections.append((line[3:].strip(), []))
        elif line and sections:
            sections[-1][1].append(line)
    return [
        Passage(
            passage_id=f"{page_id}#{_slug(title)}",
            page_title=page_title,
            section_title=title,
            text=" ".join(lines),
        )
        for title, lines in sections
        if lines
    ]


class KnowledgeBase:
    """Searches help-page passages, by meaning when possible and by keywords otherwise."""

    def __init__(self, passages: list[Passage], embedder: Embedder | None = None) -> None:
        self.passages = passages
        self._embedder = embedder
        self._vectors: list[list[float]] | None = None
        self.mode = "keyword"
        if embedder is not None:
            try:
                self._vectors = embedder([_embedding_text(p) for p in passages])
                self.mode = "embedding"
            except Exception:  # fall back to keywords rather than failing to start
                self._vectors = None

    def search(self, query: str, k: int = 3) -> list[SearchHit]:
        if self._vectors is not None and self._embedder is not None:
            try:
                query_vector = self._embedder([query])[0]
                scored = [
                    SearchHit(p, _cosine(query_vector, v))
                    for p, v in zip(self.passages, self._vectors, strict=True)
                ]
                return sorted(scored, key=lambda hit: hit.score, reverse=True)[:k]
            except Exception:
                pass  # this query falls back to keyword search
        return self._keyword_search(query, k)

    def get(self, passage_id: str) -> Passage | None:
        return next((p for p in self.passages if p.passage_id == passage_id), None)

    def _keyword_search(self, query: str, k: int) -> list[SearchHit]:
        query_words = _keywords(query)
        hits = []
        for passage in self.passages:
            words = _keywords(_embedding_text(passage))
            overlap = len(query_words & words)
            if overlap:
                hits.append(SearchHit(passage, overlap / len(query_words)))
        return sorted(hits, key=lambda hit: hit.score, reverse=True)[:k]


def _embedding_text(passage: Passage) -> str:
    return f"{passage.label}. {passage.text}"


def _keywords(text: str) -> set[str]:
    return {w for w in _WORD.findall(text.lower()) if w not in _STOPWORDS}


def _slug(text: str) -> str:
    return "-".join(_WORD.findall(text.lower()))


def _cosine(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b, strict=True))
    norm = math.sqrt(sum(x * x for x in a)) * math.sqrt(sum(y * y for y in b))
    return dot / norm if norm else 0.0
