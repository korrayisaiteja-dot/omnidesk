"""Request/response models, including the interactive widgets (pickers).

The widget set mirrors rich-messaging channels such as Apple Messages for
Business / WhatsApp interactive messages: list pickers, time pickers, quick
replies, confirm buttons and info cards. The web UI renders them; a channel
adapter could map them to WhatsApp or Apple formats instead.
"""
from __future__ import annotations

from typing import Literal

from pydantic import BaseModel, Field

Business = Literal["shop", "bank", "clinic"]


class Item(BaseModel):
    id: str
    title: str
    subtitle: str | None = None
    badge: str | None = None


class Widget(BaseModel):
    type: Literal["list_picker", "time_picker", "quick_replies", "confirm", "card"]
    title: str | None = None
    # Action name sent back when the customer picks an item, e.g. "shop.cancel.pick".
    action: str | None = None
    items: list[Item] = []
    # For cards: label/value rows.
    fields: list[tuple[str, str]] = []


class Source(BaseModel):
    n: int
    source: str | None = None
    section: str | None = None
    snippet: str = ""


class Reply(BaseModel):
    text: str
    widgets: list[Widget] = []
    intent: str | None = None
    provider: str | None = None  # which LLM wrote the text, if any
    sources: list[Source] = []
    handoff: dict | None = None
    api_calls: list[str] = []  # business API calls made for this turn (shown in the UI)


class Action(BaseModel):
    name: str = Field(max_length=80)
    value: str = Field(max_length=200)
    label: str | None = Field(default=None, max_length=200)


class ChatRequest(BaseModel):
    session_id: str = Field(min_length=4, max_length=64)
    business: Business
    message: str | None = Field(default=None, max_length=1000)
    action: Action | None = None


def quick(action: str, *options: tuple[str, str], title: str | None = None) -> Widget:
    return Widget(type="quick_replies", action=action, title=title,
                  items=[Item(id=i, title=t) for i, t in options])
