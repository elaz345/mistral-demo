"""Builds the assistant with demo data. Used by the terminal chat and the Streamlit app."""

from __future__ import annotations

from pathlib import Path

from support_assistant.config import Settings
from support_assistant.core_banking import CoreBankingSystem, build_demo_bank
from support_assistant.knowledge import KnowledgeBase, load_help_pages
from support_assistant.llm import LLMClient, MistralLLM
from support_assistant.orchestrator import Assistant
from support_assistant.session import CustomerSession

HELP_PAGES_DIR = Path(__file__).resolve().parents[2] / "data" / "help_pages"
DEMO_SESSION = CustomerSession(
    customer_id="C-1001", display_name="Camille Martin", home_branch="Lyon Centre"
)
# A short delay on each core banking call so timings in the demo look realistic.
DEMO_BANK_LATENCY_SECONDS = 0.15


def build_knowledge(llm: LLMClient) -> KnowledgeBase:
    """Load the help pages and embed them once."""
    return KnowledgeBase(load_help_pages(HELP_PAGES_DIR), embedder=llm.embed)


def build_assistant(
    settings: Settings | None = None,
    llm: LLMClient | None = None,
    knowledge: KnowledgeBase | None = None,
    bank: CoreBankingSystem | None = None,
) -> Assistant:
    settings = settings or Settings.from_env()
    llm = llm or MistralLLM(settings)
    return Assistant(
        llm=llm,
        settings=settings,
        bank=bank or build_demo_bank(latency_seconds=DEMO_BANK_LATENCY_SECONDS),
        session=DEMO_SESSION,
        knowledge=knowledge or build_knowledge(llm),
    )
