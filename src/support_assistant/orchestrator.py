"""The orchestrator: runs one customer message through guardrails, router and agents.

Every step is recorded in a trace. The engineer view draws the trace as a flow diagram,
so the panel can see exactly which path each message took and how long each step took.

Confirming an action does not go through any model: the customer's tap goes straight to
the tool gateway. Only the customer can approve an action.
"""

from __future__ import annotations

import time
from collections.abc import Callable
from dataclasses import dataclass, field
from enum import StrEnum

from support_assistant.agents.account import AccountAgent
from support_assistant.agents.base import AgentReply, HandoffTicket, elapsed_ms
from support_assistant.agents.faq import FAQAgent
from support_assistant.agents.handoff import CARD_LINE, HandoffAgent
from support_assistant.agents.router import Intent, Route, Router
from support_assistant.agents.transaction import TransactionAgent
from support_assistant.config import Settings
from support_assistant.core_banking import CoreBankingSystem
from support_assistant.guardrails import (
    BLOCKED_REPLIES,
    Verdict,
    check_input,
    check_output,
    mentions_stolen_card,
)
from support_assistant.knowledge import KnowledgeBase
from support_assistant.llm import CallStats, LLMClient, LLMError, Message
from support_assistant.policy import ActionOutcome, ActionStatus, PendingAction, ToolGateway
from support_assistant.session import CustomerSession
from support_assistant.tools import RiskTier


class Node(StrEnum):
    """Boxes in the engineer view's flow diagram."""

    MESSAGE = "message"
    INPUT_GUARDRAILS = "input_guardrails"
    ORCHESTRATOR = "orchestrator"
    FAQ = "faq"
    ACCOUNT = "account"
    TRANSACTION = "transaction"
    HANDOFF = "handoff"
    HELP_PAGES = "help_pages"
    POLICY = "policy"
    CORE_BANKING = "core_banking"
    HUMAN_ADVISER = "human_adviser"
    REPLY = "reply"


class StepStatus(StrEnum):
    OK = "ok"
    BLOCKED = "blocked"
    WARNING = "warning"
    ERROR = "error"


@dataclass(frozen=True)
class TraceStep:
    node: Node
    detail: str
    status: StepStatus = StepStatus.OK
    latency_ms: int | None = None


@dataclass
class Turn:
    """Everything the UI needs to show one assistant reply."""

    reply: str
    trace: list[TraceStep]
    agent: str | None = None
    language: str = "en"
    sources: list[str] = field(default_factory=list)
    choices: list[str] = field(default_factory=list)
    pending_action: PendingAction | None = None
    handoff: HandoffTicket | None = None
    llm_calls: list[CallStats] = field(default_factory=list)
    total_latency_ms: int = 0
    english_translation: str | None = None

    @property
    def path(self) -> list[Node]:
        return [step.node for step in self.trace]

    @property
    def awaiting_code(self) -> bool:
        return self.pending_action is not None and (
            self.pending_action.status is ActionStatus.AWAITING_CODE
        )

    @property
    def total_cost_usd(self) -> float | None:
        known = [call.cost_usd for call in self.llm_calls if call.cost_usd is not None]
        return sum(known) if known else None


# After this many messages in a row that the assistant could not resolve, a person takes over.
MAX_UNRESOLVED_TURNS = 2

CLARIFY_REPLY = (
    "I want to make sure I help with the right thing. "
    "Could you tell me a bit more about what you need?"
)
OFF_TOPIC_REPLY = (
    "I can help with your accounts, cards and questions about the bank. What can I do for you?"
)
TECHNICAL_ERROR_REPLY = (
    "Sorry, I'm having trouble right now. Please try again in a moment, "
    "or I can connect you with an adviser."
)
# A stolen card can't wait for office hours, whichever agent answers: always give the 24/7 line
# and a one-tap way to lock the card. Written by code, so it is there even if a model errs.
STOLEN_CARD_HELP = {
    "en": f"If your card was stolen, lock it here now and call our 24/7 card line on {CARD_LINE} "
          "to cancel it and order a replacement.",
    "fr": f"Si votre carte a été volée, bloquez-la ici dès maintenant et appelez notre ligne "
          f"cartes 24h/24 au {CARD_LINE} pour la faire opposer et en commander une nouvelle.",
    "es": f"Si le han robado la tarjeta, bloquéela aquí ahora y llame a nuestra línea de "
          f"tarjetas 24/7 al {CARD_LINE} para cancelarla y pedir una nueva.",
}  # fmt: skip
LOCK_CHOICE = {"en": "Lock my card", "fr": "Bloquer ma carte", "es": "Bloquear mi tarjeta"}
TRANSLATION_PROMPT = "Translate the following text into English. Reply with the translation only."


class Assistant:
    """One customer's conversation with the assistant."""

    def __init__(
        self,
        llm: LLMClient,
        settings: Settings,
        bank: CoreBankingSystem,
        session: CustomerSession,
        knowledge: KnowledgeBase,
    ) -> None:
        self.llm = llm
        self.settings = settings
        self.bank = bank
        self.session = session
        self.gateway = ToolGateway(bank, session)
        self.router = Router(llm, settings)
        self.handoff_agent = HandoffAgent(llm, settings)
        self.agents = {
            Intent.FAQ: FAQAgent(llm, knowledge, settings),
            Intent.ACCOUNT: AccountAgent(llm, self.gateway, settings),
            Intent.TRANSACTION: TransactionAgent(llm, self.gateway, settings),
        }
        self.history: list[Message] = []
        self.handoff_queue: list[HandoffTicket] = []
        self._unresolved_streak = 0

    # Customer messages --------------------------------------------------------------

    def send(self, message: str) -> Turn:
        started = time.perf_counter()
        trace = [TraceStep(Node.MESSAGE, "customer message")]

        check = check_input(message, self.llm)
        trace.append(_guardrail_step(check.verdict, check.notes, check.flagged_categories,
                                     check.latency_ms))  # fmt: skip

        if check.verdict in BLOCKED_REPLIES:
            turn = Turn(BLOCKED_REPLIES[check.verdict], trace)
            return self._finish(turn, check.text, started)

        try:
            if check.verdict is Verdict.ESCALATE:
                reply = self.handoff_agent.handle(
                    check.text, self.session, self.history, urgent=True
                )
                route = Route(Intent.HANDOFF, "en", 1.0, None)
                trace.append(TraceStep(Node.ORCHESTRATOR, "escalated by guardrails, urgent"))
            else:
                route = self.router.route(check.text, self.history)
                trace.append(_router_step(route))
                reply = self._dispatch(route, check.text)
        except LLMError as error:
            trace.append(TraceStep(Node.ORCHESTRATOR, f"model error: {error}", StepStatus.ERROR))
            return self._finish(Turn(TECHNICAL_ERROR_REPLY, trace), check.text, started)
        except Exception as error:  # last line of defence: never show a crash to a customer
            detail = f"unexpected error: {type(error).__name__}"
            trace.append(TraceStep(Node.ORCHESTRATOR, detail, StepStatus.ERROR))
            return self._finish(Turn(TECHNICAL_ERROR_REPLY, trace), check.text, started)

        unresolved = (reply is None and not route.is_confident) or (
            reply is not None and not reply.resolved
        )
        self._unresolved_streak = self._unresolved_streak + 1 if unresolved else 0
        calls = _calls(route)
        if reply is not None:
            trace.extend(_agent_steps(reply))
            calls += reply.llm_calls

        if self._unresolved_streak >= MAX_UNRESOLVED_TURNS:
            # The assistant has not been able to help twice in a row: a person takes over,
            # with a summary of the conversation so far.
            self._unresolved_streak = 0
            trace.append(
                TraceStep(
                    Node.ORCHESTRATOR,
                    f"{MAX_UNRESOLVED_TURNS} unresolved messages in a row: passing to an adviser",
                    StepStatus.WARNING,
                )
            )
            reply = self.handoff_agent.handle(check.text, self.session, self.history)
            trace.extend(_agent_steps(reply))
            calls += reply.llm_calls

        stolen = mentions_stolen_card(check.text)
        if reply is None:  # handled without an agent (clarify or off topic)
            text = CLARIFY_REPLY if not route.is_confident else OFF_TOPIC_REPLY
            choices: list[str] = []
            if stolen:
                text, choices = _stolen_card_help(route.language), [_lock_choice(route.language)]
                trace.append(TraceStep(Node.ORCHESTRATOR, "stolen card: 24/7 line and lock option"))
            turn = Turn(text, trace, language=route.language, choices=choices, llm_calls=calls)
            return self._finish(turn, check.text, started)

        output = check_output(reply.text, sources_required=reply.sources_required,
                              sources=reply.sources)  # fmt: skip
        text, choices = output.text, reply.choices
        if stolen and CARD_LINE not in text:
            text = f"{text}\n\n{_stolen_card_help(route.language)}"
            # The card agent already offers the customer's own cards to choose from.
            if reply.agent != "transaction" and reply.pending_action is None:
                choices = [*choices, _lock_choice(route.language)]
            trace.append(TraceStep(Node.ORCHESTRATOR, "stolen card: 24/7 line and lock option"))
        if reply.handoff:
            self.handoff_queue.append(reply.handoff)
        turn = Turn(
            reply=text,
            trace=trace,
            agent=reply.agent,
            language=route.language,
            sources=reply.sources,
            choices=choices,
            pending_action=reply.pending_action,
            handoff=reply.handoff,
            llm_calls=calls,
        )
        return self._finish(turn, check.text, started, output.notes)

    # Customer taps (no model involved) ------------------------------------------------

    def confirm(self, action_id: str) -> Turn:
        return self._action_turn("customer tapped confirm", self.gateway.confirm, action_id)

    def submit_code(self, action_id: str, code: str) -> Turn:
        return self._action_turn(
            "customer entered a one-time code",
            lambda a: self.gateway.submit_code(a, code),
            action_id,
        )

    def cancel(self, action_id: str) -> Turn:
        return self._action_turn("customer tapped cancel", self.gateway.cancel, action_id)

    # Internals ----------------------------------------------------------------------

    def _dispatch(self, route: Route, text: str) -> AgentReply | None:
        if not route.is_confident or route.intent is Intent.OFF_TOPIC:
            return None
        if route.intent is Intent.HANDOFF:
            return self.handoff_agent.handle(text, self.session, self.history)
        return self.agents[route.intent].handle(
            text, self.session, self.history, language=route.language
        )

    def _action_turn(
        self, label: str, operation: Callable[[str], ActionOutcome], action_id: str
    ) -> Turn:
        started = time.perf_counter()
        outcome = operation(action_id)
        trace = [TraceStep(Node.MESSAGE, label), _policy_step_for(outcome)]
        if outcome.status is ActionStatus.COMPLETED:
            trace.append(TraceStep(Node.CORE_BANKING, f"executed, reference {outcome.reference}"))
        elif outcome.status is ActionStatus.FAILED and outcome.action is not None:
            trace.append(TraceStep(Node.CORE_BANKING, "not responding", StepStatus.ERROR))
        # Keep the action open while it waits for a code, or after an outage so it can be retried.
        still_open = outcome.status is ActionStatus.AWAITING_CODE or (
            outcome.status is ActionStatus.FAILED and outcome.action is not None
        )
        pending = outcome.action if still_open else None
        turn = Turn(outcome.message, trace, agent="transaction", pending_action=pending)
        return self._finish(turn, None, started)

    def _finish(
        self,
        turn: Turn,
        user_text: str | None,
        started: float,
        output_notes: list[str] | None = None,
    ) -> Turn:
        notes = output_notes or []
        detail = "; ".join(notes) if notes else "passed"
        status = StepStatus.WARNING if notes else StepStatus.OK
        turn.trace.append(TraceStep(Node.REPLY, f"output checks {detail}", status))

        if turn.language != "en":
            turn.english_translation = self._translate_for_display(turn)

        if user_text is not None:
            self.history.append({"role": "user", "content": user_text})
        self.history.append({"role": "assistant", "content": turn.reply})
        turn.total_latency_ms = elapsed_ms(started)
        return turn

    def _translate_for_display(self, turn: Turn) -> str | None:
        """English version of a non-English reply, shown only in the engineer view."""
        try:
            result = self.llm.chat(
                [
                    {"role": "system", "content": TRANSLATION_PROMPT},
                    {"role": "user", "content": turn.reply},
                ],
                model=self.settings.router_model,
                purpose="display_translation",
                reasoning_effort=self.settings.router_reasoning_effort,
            )
        except LLMError:
            return None
        turn.llm_calls.append(result.stats)
        return result.content.strip()


def _calls(route: Route) -> list[CallStats]:
    return [route.stats] if route.stats else []


def _guardrail_step(
    verdict: Verdict, notes: list[str], categories: list[str], latency_ms: int
) -> TraceStep:
    if verdict is Verdict.ALLOW:
        # Allowed, but something worth seeing: a redaction, a borderline score, or no moderation.
        status = StepStatus.WARNING if notes else StepStatus.OK
    elif verdict is Verdict.ESCALATE:
        status = StepStatus.WARNING
    else:
        status = StepStatus.BLOCKED
    parts = [verdict.value.replace("_", " ")]
    if categories:
        parts.append("flagged: " + ", ".join(categories))
    parts.extend(notes)
    return TraceStep(Node.INPUT_GUARDRAILS, "; ".join(parts), status, latency_ms)


def _router_step(route: Route) -> TraceStep:
    status = StepStatus.OK if route.is_confident else StepStatus.WARNING
    detail = (
        f"routed to {route.intent.value} · confidence {route.confidence:.2f} · "
        f"language {route.language}"
    )
    latency = route.stats.latency_ms if route.stats else None
    if route.stats and route.stats.used_fallback:
        detail += f" · fallback model ({route.stats.fallback_reason})"
        status = StepStatus.WARNING
    return TraceStep(Node.ORCHESTRATOR, detail, status, latency)


def _agent_steps(reply: AgentReply) -> list[TraceStep]:
    node = Node(reply.agent)
    model_ms = sum(call.latency_ms for call in reply.llm_calls)
    steps = [TraceStep(node, "; ".join(reply.notes) or "handled", latency_ms=model_ms)]

    if reply.agent == Node.FAQ:
        used = ", ".join(reply.sources) if reply.sources else "no matching section"
        steps.append(TraceStep(Node.HELP_PAGES, used))

    if reply.tool_records:
        calls = ", ".join(f"{r.name} → {r.outcome}" for r in reply.tool_records)
        blocked = any(r.outcome == "blocked_by_policy" for r in reply.tool_records)
        steps.append(
            TraceStep(Node.POLICY, calls, StepStatus.BLOCKED if blocked else StepStatus.OK)
        )
        bank_calls = [r for r in reply.tool_records if r.reached_bank]
        if bank_calls:
            down = any(r.outcome == "service_unavailable" for r in bank_calls)
            steps.append(
                TraceStep(
                    Node.CORE_BANKING,
                    "not responding" if down else f"{len(bank_calls)} call(s)",
                    StepStatus.ERROR if down else StepStatus.OK,
                    sum(r.latency_ms for r in bank_calls),
                )
            )

    if reply.handoff:
        ticket = reply.handoff
        steps.append(
            TraceStep(Node.HUMAN_ADVISER, f"ticket {ticket.ticket_id}, priority {ticket.priority}")
        )
    return steps


def _policy_step_for(outcome: ActionOutcome) -> TraceStep:
    action = outcome.action
    tier = f"risk tier {action.risk.value}" if action else "no open request"
    if outcome.status is ActionStatus.AWAITING_CODE:
        return TraceStep(Node.POLICY, f"{tier}: one-time code sent", StepStatus.WARNING)
    if outcome.status is ActionStatus.COMPLETED:
        extra = ", code verified" if action and action.risk is RiskTier.STEP_UP else ""
        return TraceStep(Node.POLICY, f"{tier}: confirmed by customer{extra}")
    if outcome.status is ActionStatus.CANCELLED:
        return TraceStep(Node.POLICY, f"{tier}: cancelled", StepStatus.WARNING)
    return TraceStep(Node.POLICY, f"{tier}: {outcome.status.value}", StepStatus.WARNING)


def _stolen_card_help(language: str) -> str:
    return STOLEN_CARD_HELP.get(language, STOLEN_CARD_HELP["en"])


def _lock_choice(language: str) -> str:
    return LOCK_CHOICE.get(language, LOCK_CHOICE["en"])
