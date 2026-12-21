"""Tests for loading and searching the help pages."""

from pathlib import Path

import pytest

from support_assistant.knowledge import KnowledgeBase, load_help_pages
from tests.fakes import hashed_bag_of_words

HELP_PAGES = Path(__file__).resolve().parents[1] / "data" / "help_pages"


@pytest.fixture(scope="module")
def passages():
    return load_help_pages(HELP_PAGES)


def test_every_section_becomes_a_passage_with_a_unique_id(passages) -> None:
    ids = [p.passage_id for p in passages]
    assert len(ids) == len(set(ids))
    assert "branches#holiday-hours" in ids
    assert all(p.text for p in passages)


def test_keyword_search_finds_branch_hours(passages) -> None:
    kb = KnowledgeBase(passages)
    top = kb.search("What are the opening hours of Lyon Centre branch?")[0]
    assert top.passage.passage_id == "branches#lyon-centre-branch"
    assert kb.mode == "keyword"


def test_embedding_search_is_used_when_available(passages) -> None:
    def embed(texts):
        return [hashed_bag_of_words(t) for t in texts]

    kb = KnowledgeBase(passages, embedder=embed)
    assert kb.mode == "embedding"
    assert kb.search("lost card lock")[0].passage.page_title == "Lost or stolen card"


def test_falls_back_to_keywords_if_embeddings_fail(passages) -> None:
    def broken(_texts):
        raise ConnectionError("embeddings down")

    kb = KnowledgeBase(passages, embedder=broken)
    assert kb.mode == "keyword"
    assert kb.search("contactless limit")
