"""Draws the engineer view's flow diagram as SVG, highlighting the path a message took."""

from __future__ import annotations

from dataclasses import dataclass
from html import escape

from support_assistant.orchestrator import Node, StepStatus, TraceStep

# Colours (fill, stroke, text). Mistral orange marks the path taken.
_IDLE = ("#F1F1EF", "#CFCFCF", "#8A8A8A")
_STYLES = {
    StepStatus.OK: ("#FFF1EA", "#FA500F", "#8A2E06"),
    StepStatus.WARNING: ("#FDF3DC", "#C98A0B", "#6B4A04"),
    StepStatus.BLOCKED: ("#FDECEC", "#C4001D", "#7A0012"),
    StepStatus.ERROR: ("#FDECEC", "#C4001D", "#7A0012"),
}
_ACTIVE_EDGE = "#FA500F"
_IDLE_EDGE = "#C8C8C8"


@dataclass(frozen=True)
class Box:
    x: int
    y: int
    width: int
    label: str
    height: int = 34

    @property
    def centre_x(self) -> int:
        return self.x + self.width // 2

    @property
    def bottom(self) -> int:
        return self.y + self.height


BOXES: dict[Node, Box] = {
    Node.MESSAGE: Box(100, 10, 200, "Customer message"),
    Node.INPUT_GUARDRAILS: Box(100, 62, 200, "Input guardrails"),
    Node.ORCHESTRATOR: Box(100, 114, 200, "Orchestrator"),
    Node.FAQ: Box(14, 170, 86, "FAQ"),
    Node.ACCOUNT: Box(106, 170, 86, "Account"),
    Node.TRANSACTION: Box(198, 170, 86, "Transaction"),
    Node.HANDOFF: Box(290, 170, 86, "Handoff"),
    Node.HELP_PAGES: Box(14, 226, 86, "Help pages"),
    Node.POLICY: Box(106, 226, 178, "Policy layer"),
    Node.HUMAN_ADVISER: Box(290, 226, 86, "Adviser"),
    Node.CORE_BANKING: Box(106, 282, 178, "Core banking"),
    Node.REPLY: Box(100, 338, 200, "Reply + output checks"),
}

# Edges as (from, to, SVG path). Paths bend around boxes so no line crosses a box.
EDGES: list[tuple[Node, Node, str]] = [
    (Node.MESSAGE, Node.INPUT_GUARDRAILS, "M200 44 L200 60"),
    (Node.INPUT_GUARDRAILS, Node.ORCHESTRATOR, "M200 96 L200 112"),
    (Node.ORCHESTRATOR, Node.FAQ, "M180 148 L57 168"),
    (Node.ORCHESTRATOR, Node.ACCOUNT, "M192 148 L149 168"),
    (Node.ORCHESTRATOR, Node.TRANSACTION, "M208 148 L241 168"),
    (Node.ORCHESTRATOR, Node.HANDOFF, "M220 148 L333 168"),
    (Node.FAQ, Node.HELP_PAGES, "M57 204 L57 224"),
    (Node.ACCOUNT, Node.POLICY, "M149 204 L149 224"),
    (Node.TRANSACTION, Node.POLICY, "M241 204 L241 224"),
    (Node.HANDOFF, Node.HUMAN_ADVISER, "M333 204 L333 224"),
    (Node.POLICY, Node.CORE_BANKING, "M195 260 L195 280"),
    (Node.CORE_BANKING, Node.REPLY, "M195 316 L195 336"),
    (Node.HELP_PAGES, Node.REPLY, "M57 260 L57 355 L98 355"),
    (Node.HUMAN_ADVISER, Node.REPLY, "M333 260 L333 355 L302 355"),
    # A blocked message goes straight from the guardrails to the reply.
    (Node.INPUT_GUARDRAILS, Node.REPLY, "M100 79 L6 79 L6 365 L98 365"),
]

VIEWBOX_HEIGHT = 384


def render_flow_svg(trace: list[TraceStep]) -> str:
    """Return an SVG diagram with the nodes and edges of this trace highlighted."""
    status_by_node: dict[Node, StepStatus] = {}
    for step in trace:
        # Show the worst status if a node appears more than once.
        if _severity(step.status) >= _severity(status_by_node.get(step.node, StepStatus.OK)):
            status_by_node[step.node] = step.status
    taken = {(a.node, b.node) for a, b in zip(trace, trace[1:], strict=False)}

    parts = [
        f'<svg viewBox="0 0 400 {VIEWBOX_HEIGHT}" width="100%" role="img" '
        'xmlns="http://www.w3.org/2000/svg" font-family="sans-serif">',
        "<title>Path taken by the last message</title>",
        f"<defs>{_marker('arrow-active', _ACTIVE_EDGE)}{_marker('arrow-idle', _IDLE_EDGE)}</defs>",
    ]
    for start, end, path in EDGES:
        active = (start, end) in taken
        colour, width, marker = (
            (_ACTIVE_EDGE, 1.6, "arrow-active") if active else (_IDLE_EDGE, 0.8, "arrow-idle")
        )
        parts.append(
            f'<path d="{path}" fill="none" stroke="{colour}" stroke-width="{width}" '
            f'marker-end="url(#{marker})"/>'
        )
    for node, box in BOXES.items():
        fill, stroke, text = _STYLES[status_by_node[node]] if node in status_by_node else _IDLE
        weight = 600 if node in status_by_node else 400
        parts.append(
            f'<rect x="{box.x}" y="{box.y}" width="{box.width}" height="{box.height}" rx="6" '
            f'fill="{fill}" stroke="{stroke}" stroke-width="0.9"/>'
            f'<text x="{box.centre_x}" y="{box.y + box.height / 2}" text-anchor="middle" '
            f'dominant-baseline="central" font-size="12.5" font-weight="{weight}" '
            f'fill="{text}">{escape(box.label)}</text>'
        )
    parts.append("</svg>")
    return "".join(parts)


def _marker(marker_id: str, colour: str) -> str:
    return (
        f'<marker id="{marker_id}" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" '
        f'markerHeight="7" orient="auto"><path d="M0 0 L10 5 L0 10 z" fill="{colour}"/></marker>'
    )


def _severity(status: StepStatus) -> int:
    order = [StepStatus.OK, StepStatus.WARNING, StepStatus.BLOCKED, StepStatus.ERROR]
    return order.index(status)
