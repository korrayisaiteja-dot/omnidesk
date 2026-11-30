"""Intent detection: fast keyword rules first, LLM only when the rules are unsure.

Transactional intents (cancel, block card, book slot) must be reliable, so they
are matched with explicit rules. Anything the rules don't catch goes to the LLM
for classification when one is available, and otherwise to the FAQ (RAG) path.
"""
from __future__ import annotations

import re

from langchain_core.messages import HumanMessage, SystemMessage

from .llm import LLMRouter

# intent -> (description, [regex patterns])
INTENTS: dict[str, dict[str, tuple[str, list[str]]]] = {
    "shop": {
        "track_order": ("where an order is / delivery status",
                        [r"\btrack", r"where('?s| is) my (order|parcel|package)", r"order status",
                         r"\bnot (arrived|delivered|received)", r"\bwhen will .*(arrive|deliver)"]),
        "cancel_order": ("cancel an order", [r"\bcancel", r"don'?t want (this|the|my) order"]),
        "refund": ("refund or return an item / refund status",
                   [r"\brefund", r"\breturn (an?|the|my|this) (item|order|product)",
                    r"want to return", r"money back", r"\bdamaged\b", r"wrong item"]),
        "delivery_slot": ("choose or change a delivery time slot",
                          [r"\bslot\b", r"delivery (time|date)", r"schedule (the )?delivery",
                           r"reschedule.*deliver"]),
    },
    "bank": {
        "block_card": ("block or lock a lost/stolen card",
                       [r"\bblock", r"\block (my )?card", r"lost (my )?card", r"card.*(stolen|lost)",
                        r"\bstole"]),
        "dispute": ("dispute an unknown or wrong transaction / fraud",
                    [r"\bdispute", r"\bfraud", r"didn'?t (make|do|authori[sz]e)", r"unknown (charge|transaction)",
                     r"charged twice", r"unauthori[sz]ed"]),
        "transactions": ("see recent transactions / statement",
                         [r"\btransactions?\b", r"statement", r"recent (payments|spends)",
                          r"\bspent\b"]),
        "branch_visit": ("book a branch visit / appointment",
                         [r"\bbranch", r"\bvisit\b", r"appointment", r"book .*slot"]),
    },
    "clinic": {
        # Checked before booking so "cancel my appointment" is not read as a new booking.
        "my_appointments": ("view, cancel or reschedule my existing appointments",
                            [r"my appointments?", r"\bcancel", r"reschedul", r"change (my )?appointment",
                             r"upcoming"]),
        "book_appointment": ("book an appointment / see a doctor",
                             [r"\bbook", r"appointment", r"see a doctor", r"consult",
                              r"\b(doctor|dr\.?)\b", r"cardiolog", r"dermatolog", r"paediatric|pediatric",
                              r"orthop", r"physician", r"skin", r"heart", r"child"]),
    },
}
COMMON = {
    "human": ("talk to a human agent / the owner",
              [r"\bhuman\b", r"\bagent\b", r"real person", r"customer care", r"\bowner\b",
               r"talk to (some|any)one", r"call me"]),
    "greeting": ("greeting or what can you do",
                 [r"^(hi|hello|hey|hii+|namaste|good (morning|afternoon|evening))\b[!. ]*$",
                  r"what can you do", r"^help$", r"^menu$", r"^start$"]),
}


def _rules(business: str) -> dict[str, tuple[str, list[str]]]:
    return {**COMMON, **INTENTS[business]}


def match_rules(business: str, text: str) -> str | None:
    t = text.lower().strip()
    # Ordered: human/greeting first, then business intents in declaration order.
    # Questions ("how long does a refund take?") are FAQ, not actions, unless they are
    # clearly about *my* order/card/appointment.
    is_question = bool(re.match(r"^(how|what|why|when|is|are|can|do|does|which)\b", t))
    personal = bool(re.search(r"\b(my|mine|me|i)\b", t))
    for intent, (_, patterns) in _rules(business).items():
        if any(re.search(p, t) for p in patterns):
            if is_question and not personal and intent not in ("human", "greeting"):
                return "faq"  # a policy question about the topic, e.g. "how long do refunds take?"
            return intent
    return None


async def classify(business: str, text: str, router: LLMRouter) -> tuple[str, str | None]:
    """Return (intent, provider). Intent "faq" means: answer from the knowledge base."""
    hit = match_rules(business, text)
    if hit:
        return hit, None
    if not router.providers:
        return "faq", None
    rules = _rules(business)
    labels = "\n".join(f"- {k}: {d}" for k, (d, _) in rules.items())
    msgs = [
        SystemMessage(
            "Classify the customer's message for a support chatbot. Reply with exactly one "
            f"label from this list and nothing else:\n{labels}\n- faq: a general question "
            "about policies, fees, timings or how something works"),
        HumanMessage(text),
    ]
    ans = await router.ainvoke(msgs)
    if ans is None:
        return "faq", None
    label = re.sub(r"[^a-z_]", "", ans.text.strip().split()[0].lower()) if ans.text.strip() else ""
    return (label if label in rules or label == "faq" else "faq"), ans.provider
