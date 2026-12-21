"""Chat with the assistant in the terminal, showing the path each message took.

Usage:  python scripts/chat.py
Type 'outage' to toggle a simulated core banking outage, 'quit' to exit.
"""

from __future__ import annotations

from support_assistant.demo import DEMO_SESSION, build_assistant
from support_assistant.orchestrator import Assistant, Turn


def show(turn: Turn, assistant: Assistant) -> Turn:
    print(f"\nassistant> {turn.reply}")
    if turn.english_translation:
        print(f"           (English: {turn.english_translation})")
    if turn.choices:
        print("           options: " + " | ".join(turn.choices))
    if turn.sources:
        print("           sources: " + "; ".join(turn.sources))

    print("  path: " + " → ".join(node.value for node in turn.path))
    for step in turn.trace:
        latency = f" ({step.latency_ms} ms)" if step.latency_ms is not None else ""
        print(f"    [{step.status.value:<7}] {step.node.value:<16} {step.detail}{latency}")
    cost = f"${turn.total_cost_usd:.5f}" if turn.total_cost_usd is not None else "n/a"
    print(f"  total: {turn.total_latency_ms} ms · est. cost {cost}")

    action = turn.pending_action
    if action is None:
        return turn
    if turn.awaiting_code:
        print(f"  [demo] code sent to phone: {assistant.gateway.codes.last_sent}")
        code = input("  enter code (blank to cancel)> ").strip()
        follow_up = (
            assistant.submit_code(action.action_id, code)
            if code
            else assistant.cancel(action.action_id)
        )
        return show(follow_up, assistant)
    answer = input(f"  {action.summary}? [y/n]> ").strip().lower()
    follow_up = (
        assistant.confirm(action.action_id)
        if answer.startswith("y")
        else assistant.cancel(action.action_id)
    )
    return show(follow_up, assistant)


def main() -> None:
    print("Loading help pages and connecting to Mistral...")
    assistant = build_assistant()
    print(f"Logged in as {DEMO_SESSION.display_name}. Type 'quit' to exit, 'outage' to toggle.")
    while True:
        message = input("\nyou> ").strip()
        if message.lower() in {"quit", "exit"}:
            break
        if message.lower() == "outage":
            assistant.bank.outage = not assistant.bank.outage
            print(f"  [demo] core banking outage: {'ON' if assistant.bank.outage else 'off'}")
            continue
        if message:
            show(assistant.send(message), assistant)


if __name__ == "__main__":
    main()
