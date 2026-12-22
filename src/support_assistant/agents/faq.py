"""FAQ agent: answers general questions from the bank's help pages only."""

from __future__ import annotations

import json

from support_assistant.agents.base import HISTORY_TURNS, AgentReply
from support_assistant.config import Settings
from support_assistant.guardrails import NO_SOURCE_REPLACEMENT
from support_assistant.knowledge import KnowledgeBase, SearchHit
from support_assistant.llm import LLMClient, Message
from support_assistant.session import CustomerSession

SYSTEM_PROMPT = """You are the help-centre assistant of a retail bank.
Answer the customer's question using ONLY the help-page extracts provided.
- If the extracts do not contain the answer, set "answerable" to false. Never guess.
- Keep the answer to one to three short sentences, in plain text without Markdown.
- Reply in the same language the customer wrote in.
- Never give financial or investment advice.
- List in "source_ids" the IDs of the extracts you used."""

ANSWER_SCHEMA = {
    "type": "object",
    "properties": {
        "answerable": {"type": "boolean"},
        "answer": {"type": "string"},
        "source_ids": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["answerable", "answer", "source_ids"],
    "additionalProperties": False,
}

SEARCH_RESULTS = 3


class FAQAgent:
    name = "faq"

    def __init__(self, llm: LLMClient, knowledge: KnowledgeBase, settings: Settings) -> None:
        self.llm = llm
        self.knowledge = knowledge
        self.settings = settings

    def handle(
        self,
        message: str,
        session: CustomerSession,
        history: list[Message],
        *,
        language: str = "en",  # unused: the model answers in the customer's language itself
    ) -> AgentReply:
        hits = self.knowledge.search(message, k=SEARCH_RESULTS)
        notes = [
            f"search ({self.knowledge.mode}): " + ", ".join(h.passage.passage_id for h in hits)
        ]
        if not hits:
            return AgentReply(
                self.name, NO_SOURCE_REPLACEMENT, sources_required=True, notes=notes, resolved=False
            )

        result = self.llm.chat(
            [
                {"role": "system", "content": SYSTEM_PROMPT},
                *history[-HISTORY_TURNS:],
                {"role": "user", "content": _build_prompt(message, session, hits)},
            ],
            model=self.settings.agent_model,
            purpose="faq_answer",
            json_schema=ANSWER_SCHEMA,
            reasoning_effort=self.settings.agent_reasoning_effort,
        )
        reply = AgentReply(
            self.name,
            NO_SOURCE_REPLACEMENT,
            sources_required=True,
            resolved=False,  # until a grounded answer is confirmed below
            llm_calls=[result.stats],
            notes=notes,
        )

        try:
            parsed = json.loads(result.content)
        except json.JSONDecodeError:
            reply.notes.append("answer was not valid JSON")
            return reply

        # Only accept sources that were actually provided: the model cannot cite a page
        # it was not shown.
        shown = {hit.passage.passage_id: hit.passage for hit in hits}
        used = [shown[i] for i in parsed.get("source_ids", []) if i in shown]
        if parsed.get("answerable") and parsed.get("answer") and used:
            reply.text = parsed["answer"].strip()
            reply.sources = [passage.label for passage in used]
            reply.resolved = True
        else:
            reply.notes.append("not answerable from the help pages")
        return reply


def _build_prompt(message: str, session: CustomerSession, hits: list[SearchHit]) -> str:
    extracts = "\n\n".join(
        f"[{hit.passage.passage_id}] {hit.passage.label}\n{hit.passage.text}" for hit in hits
    )
    branch = session.home_branch or "unknown"
    return (
        f"Customer's home branch: {branch}\n\n"
        f"Help-page extracts:\n{extracts}\n\n"
        f"Customer question: {message}"
    )
