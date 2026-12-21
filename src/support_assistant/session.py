"""The logged-in customer's session.

The customer's identity comes from the bank's own login, never from the conversation.
Tools read the customer ID from here, so the model cannot be talked into acting for
someone else.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class CustomerSession:
    customer_id: str
    display_name: str
    home_branch: str | None = None
    authenticated: bool = True
    channel: str = "mobile_app"
