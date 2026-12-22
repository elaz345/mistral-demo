"""Streamlit app: a customer view and an engineer view of the same conversation.

Customer view: what a customer would see in the bank's app.
Engineer view: the same conversation, plus a diagram of the path each message took
and the details behind it (timings, models, cost, audit log).
"""

from __future__ import annotations

import base64
from collections.abc import Callable
from dataclasses import dataclass
from html import escape

import pandas as pd
import streamlit as st

from support_assistant.config import Settings
from support_assistant.core_banking import CardStatus
from support_assistant.demo import DEMO_SESSION, build_assistant, build_knowledge
from support_assistant.knowledge import KnowledgeBase
from support_assistant.llm import LLMClient, MistralLLM
from support_assistant.orchestrator import Assistant, Node, Turn
from support_assistant.policy import ActionStatus, PendingAction
from support_assistant.ui.flow_diagram import render_flow_svg
from support_assistant.ui.scenarios import QUICK_REPLIES, SCENARIOS
from support_assistant.ui.styles import CSS

CUSTOMER_VIEW = "Customer view"
ENGINEER_VIEW = "Engineer view"


@dataclass(frozen=True)
class ChatEntry:
    role: str  # "customer", "assistant" or "tap"
    text: str


# Setup ----------------------------------------------------------------------------------


@st.cache_resource(show_spinner="Connecting to Mistral and loading help pages...")
def shared_resources() -> tuple[Settings, LLMClient, KnowledgeBase]:
    """Created once per server: the model client and the embedded help pages."""
    settings = Settings.from_env()
    llm = MistralLLM(settings)
    return settings, llm, build_knowledge(llm)


def get_assistant() -> Assistant:
    """One assistant (and simulated bank) per browser session."""
    if "assistant" not in st.session_state:
        settings, llm, knowledge = shared_resources()
        st.session_state.assistant = build_assistant(settings, llm, knowledge)
        st.session_state.chat = []
        st.session_state.last_turn = None
    return st.session_state.assistant


def reset_conversation() -> None:
    for key in ("assistant", "chat", "last_turn", "pending_message"):
        st.session_state.pop(key, None)


# Actions (each one updates the chat, then the page re-renders) ----------------------------


def send(text: str) -> None:
    """Show the customer's message straight away; the reply is fetched on the next run."""
    st.session_state.chat.append(ChatEntry("customer", text))
    st.session_state.pending_message = text
    st.rerun()


def answer_pending(assistant: Assistant) -> None:
    """Fetch the reply to a message already shown in the chat (with a typing indicator)."""
    text = st.session_state.pop("pending_message", None)
    if text is not None:
        record(assistant.send(text))
        st.rerun()


def is_waiting() -> bool:
    return "pending_message" in st.session_state


def tap(assistant: Assistant, label: str, operation: Callable[..., Turn], *args: str) -> None:
    st.session_state.chat.append(ChatEntry("tap", label))
    record(operation(*args))


def record(turn: Turn) -> None:
    st.session_state.chat.append(ChatEntry("assistant", turn.reply))
    st.session_state.last_turn = turn


def open_action() -> PendingAction | None:
    turn: Turn | None = st.session_state.last_turn
    if turn is None or turn.pending_action is None:
        return None
    action = turn.pending_action
    awaiting = (ActionStatus.AWAITING_CONFIRMATION, ActionStatus.AWAITING_CODE)
    return action if action.status in awaiting else None


# Shared components ----------------------------------------------------------------------


def action_controls(assistant: Assistant, key_prefix: str) -> None:
    """Confirmation sheet for a pending action, or the one-time code entry."""
    action = open_action()
    if action is None:
        return
    with st.container(key=f"sheet_{key_prefix}"):
        locking = action.target_status is CardStatus.LOCKED
        if action.status is ActionStatus.AWAITING_CONFIRMATION:
            note = (
                "Payments and withdrawals will stop straight away. "
                "You can unlock it any time in the app."
                if locking
                else "For your security, we'll send a one-time code to your phone."
            )
            st.html(
                f'<div class="sheet-title">{escape(action.summary)}?</div>'
                f'<div class="sheet-text">{escape(note)}</div>'
            )
            verb = "Lock card" if locking else "Unlock card"
            confirm_col, cancel_col = st.columns(2)
            if confirm_col.button(verb, type="primary", key=f"{key_prefix}_confirm",
                                  use_container_width=True):  # fmt: skip
                tap(assistant, f'Tapped "{verb}"', assistant.confirm, action.action_id)
                st.rerun()
            if cancel_col.button("Cancel", key=f"{key_prefix}_cancel", use_container_width=True):
                tap(assistant, 'Tapped "Cancel"', assistant.cancel, action.action_id)
                st.rerun()
        else:
            code_sent = assistant.gateway.codes.last_sent
            st.html(
                f'<div class="sheet-title">Enter the code sent to your phone</div>'
                f'<div class="sms">Demo SMS: your code is <b>{escape(code_sent or "")}</b></div>'
            )
            with st.form(key=f"{key_prefix}_code_form", border=False):
                code = st.text_input("One-time code", max_chars=6, key=f"{key_prefix}_code")
                verify_col, cancel_col = st.columns(2)
                verify = verify_col.form_submit_button("Verify", type="primary",
                                                       use_container_width=True)  # fmt: skip
                cancel = cancel_col.form_submit_button("Cancel", use_container_width=True)
            if verify and code:
                tap(assistant, "Entered the code", assistant.submit_code, action.action_id, code)
                st.rerun()
            if cancel:
                tap(assistant, 'Tapped "Cancel"', assistant.cancel, action.action_id)
                st.rerun()


def choice_buttons(assistant: Assistant, key: str) -> None:
    """One-tap answers to the assistant's question, e.g. which card."""
    turn: Turn | None = st.session_state.last_turn
    if turn is None or not turn.choices or open_action() is not None:
        return
    with st.container(key=key, horizontal=True):
        for index, choice in enumerate(turn.choices):
            if st.button(choice, key=f"{key}_{index}", disabled=is_waiting()):
                send(choice)


# Customer view ---------------------------------------------------------------------------


def customer_view(assistant: Assistant) -> None:
    _, phone_column, _ = st.columns([1, 1.25, 1])
    with phone_column:
        with st.container(key="phone"):
            st.html(
                '<div class="phone-header"><div class="phone-avatar">B</div><div>'
                '<div class="phone-title">Banking assistant</div>'
                '<div class="phone-subtitle">Usually replies instantly</div></div>'
                '<div class="powered">Powered by Mistral</div></div>'
            )
            st.html(_bubbles(st.session_state.chat, typing=is_waiting()))
            choice_buttons(assistant, "choices")
            action_controls(assistant, "customer")
            with st.container(key="quick", horizontal=True):
                for label, message in QUICK_REPLIES.items():
                    if st.button(label, key=f"quick_{label}", disabled=is_waiting()):
                        send(message)
            if message := st.chat_input("Message", key="customer_input", disabled=is_waiting()):
                send(message)
            answer_pending(assistant)
        st.html(
            '<div class="under-phone">Prototype prepared for BNP Paribas Customer Support '
            "· demo data only</div>"
        )


def _bubbles(chat: list[ChatEntry], typing: bool = False) -> str:
    if not chat:
        return (
            '<div class="empty-chat">Hi Camille, how can I help today? '
            "Ask about your accounts, your cards, or the bank.</div>"
        )
    bubbles = "".join(
        f'<div class="bubble {entry.role}">{_as_html(entry.text)}</div>' for entry in chat
    )
    if typing:
        bubbles += TYPING_BUBBLE
    return f'<div class="chat">{bubbles}</div>'


TYPING_BUBBLE = (
    '<div class="bubble assistant typing" aria-label="Assistant is typing">'
    "<span></span><span></span><span></span></div>"
)


# Engineer view ---------------------------------------------------------------------------


def engineer_view(assistant: Assistant) -> None:
    settings: Settings = assistant.settings
    st.html(
        '<div class="eng-header"><span class="eng-title">Banking assistant</span>'
        '<span class="eng-sub">prepared for BNP Paribas Customer Support</span>'
        f'<span class="badge">Live API · {escape(settings.router_model)} / '
        f"{escape(settings.agent_model)}</span>"
        '<span class="powered">Powered by Mistral</span></div>'
    )
    conversation, diagram = st.columns([1.05, 1], gap="large")
    with conversation:
        st.markdown("**Conversation**")
        st.html(_transcript(st.session_state.chat, typing=is_waiting()))
        choice_buttons(assistant, "eng_choices")
        action_controls(assistant, "engineer")
        if message := st.chat_input(
            "Type a message...", key="engineer_input", disabled=is_waiting()
        ):
            send(message)

    with diagram:
        st.markdown("**How the last message was handled**")
        turn: Turn | None = st.session_state.last_turn
        st.html(_svg_as_image(render_flow_svg(turn.trace if turn else [])))
        if turn and _is_customer_tap(turn):
            st.html(
                '<div class="diagram-note">Customer tap: went straight to the policy layer. '
                "No model is involved in approving an action.</div>"
            )
        with st.expander("Details: timings, language and audit log"):
            details(assistant, turn)
    answer_pending(assistant)


def _is_customer_tap(turn: Turn) -> bool:
    """A confirmation, code or cancel tap: handled by the policy layer without any model."""
    return Node.ORCHESTRATOR not in turn.path and Node.POLICY in turn.path


def _transcript(chat: list[ChatEntry], typing: bool = False) -> str:
    if not chat:
        return '<div class="empty-chat">Pick a demo scenario in the sidebar, or type below.</div>'
    lines = []
    for entry in chat:
        if entry.role == "tap":
            lines.append(f'<div class="tap-line">{escape(entry.text)}</div>')
        else:
            who = "Customer" if entry.role == "customer" else "Assistant"
            lines.append(f'<div><div class="who">{who}</div>{_as_html(entry.text)}</div>')
    if typing:
        lines.append(f'<div><div class="who">Assistant</div>{TYPING_BUBBLE}</div>')
    return f'<div class="transcript">{"".join(lines)}</div>'


def details(assistant: Assistant, turn: Turn | None) -> None:
    if turn is None:
        st.caption("Send a message to see the details.")
        return

    total, calls, cost = st.columns(3)
    total.metric("Total time", _format_duration(turn.total_latency_ms))
    calls.metric("Model calls", len(turn.llm_calls))
    cost.metric("Est. cost", _format_cost(turn.total_cost_usd))

    st.markdown(f"**Language detected:** {turn.language}")
    if turn.english_translation:
        st.markdown(f"**English version of the reply:** {turn.english_translation}")
    if turn.sources:
        st.markdown("**Sources:** " + "; ".join(turn.sources))

    st.markdown("**Steps**")
    st.dataframe(
        pd.DataFrame(
            [
                {
                    "Step": step.node.value.replace("_", " "),
                    "Status": step.status.value,
                    "Detail": step.detail,
                    "ms": step.latency_ms,
                }
                for step in turn.trace
            ]
        ),
        hide_index=True,
        use_container_width=True,
    )

    if turn.llm_calls:
        st.markdown("**Model calls**")
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Purpose": call.purpose,
                        "Model": call.model,
                        "ms": call.latency_ms,
                        "Tokens in": call.prompt_tokens,
                        "Tokens out": call.completion_tokens,
                        "Cost $": None if call.cost_usd is None else round(call.cost_usd, 6),
                        "Fallback": call.fallback_reason or "",
                    }
                    for call in turn.llm_calls
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )

    st.markdown("**Audit log**")
    if assistant.bank.audit_log:
        st.dataframe(
            pd.DataFrame(
                [
                    {
                        "Time": f"{entry.timestamp:%H:%M:%S}",
                        "Customer": entry.customer_id,
                        "Action": entry.action,
                        "Target": entry.target,
                        "By": entry.actor,
                        "Reference": entry.reference,
                    }
                    for entry in reversed(assistant.bank.audit_log)
                ]
            ),
            hide_index=True,
            use_container_width=True,
        )
    else:
        st.caption("No actions yet.")

    if assistant.handoff_queue:
        st.markdown("**Adviser queue**")
        for ticket in assistant.handoff_queue:
            st.markdown(f"- `{ticket.ticket_id}` · customer `{ticket.customer_id}` "
                        f"({ticket.priority}, {ticket.category}): {ticket.summary}")  # fmt: skip


# Sidebar and page ------------------------------------------------------------------------


def sidebar(assistant: Assistant) -> None:
    with st.sidebar:
        st.markdown("### Demo controls")
        st.caption(f"Logged in as {DEMO_SESSION.display_name} · {DEMO_SESSION.home_branch} branch")
        for scenario in SCENARIOS:
            if st.button(scenario.label, help=scenario.shows, use_container_width=True,
                         key=f"scenario_{scenario.label}", disabled=is_waiting()):  # fmt: skip
                send(scenario.message)
        st.divider()
        assistant.bank.outage = st.toggle(
            "Simulate core banking outage",
            value=assistant.bank.outage,
            help="Every call to the simulated core banking system fails, like a timeout.",
        )
        if st.button("Reset conversation", use_container_width=True):
            reset_conversation()
            st.rerun()


def main() -> None:
    st.set_page_config(page_title="Banking assistant prototype", layout="wide")
    st.html(CSS)
    try:
        assistant = get_assistant()
    except RuntimeError as error:  # e.g. missing API key
        st.error(str(error))
        st.stop()

    sidebar(assistant)
    view = st.segmented_control(
        "View",
        [CUSTOMER_VIEW, ENGINEER_VIEW],
        default=CUSTOMER_VIEW,
        key="view",
        label_visibility="collapsed",
    )
    if view == ENGINEER_VIEW:
        engineer_view(assistant)
    else:
        customer_view(assistant)


def _format_duration(milliseconds: int) -> str:
    return f"{milliseconds} ms" if milliseconds < 1000 else f"{milliseconds / 1000:.1f} s"


def _format_cost(cost_usd: float | None) -> str:
    if cost_usd is None:
        return "n/a"
    return "< $0.0001" if cost_usd < 0.0001 else f"${cost_usd:.4f}"


def _svg_as_image(svg: str) -> str:
    """Embed SVG as an image: Streamlit's HTML sanitiser strips inline SVG."""
    encoded = base64.b64encode(svg.encode("utf-8")).decode("ascii")
    return (
        f'<img src="data:image/svg+xml;base64,{encoded}" alt="Flow diagram of the last message" '
        'style="width:100%;max-width:520px;display:block;margin:0 auto;">'
    )


def _as_html(text: str) -> str:
    return escape(text).replace("\n", "<br>")
