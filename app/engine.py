"""Conversation engine: intent -> business API calls -> reply with pickers.

Two kinds of turns:
  * a typed message  -> detect intent -> start that flow (or answer via RAG)
  * a picker action  -> continue the flow it belongs to (e.g. "shop.cancel.pick")

Flows call the business APIs through BusinessClient. Every call is recorded and
returned in the reply so the UI can show exactly which API was hit.

Transactional steps never depend on the LLM: the LLM only writes FAQ answers
and classifies messages the keyword rules didn't catch. If every free LLM is
down, actions still work and FAQs fall back to the best help-article excerpt.
"""
from __future__ import annotations

import time
from collections.abc import Awaitable, Callable
from dataclasses import dataclass, field
from datetime import datetime

from .businesses.client import BusinessAPIError, BusinessClient
from .intents import classify
from .llm import LLMRouter
from .rag import KnowledgeBase
from .schemas import Item, Reply, Widget, quick

NAMES = {"shop": "NovaMart", "bank": "Kaveri Bank", "clinic": "CareWell Clinic"}

MENUS = {
    "shop": [("track_order", "Track my order"), ("cancel_order", "Cancel an order"),
             ("refund", "Return / refund"), ("delivery_slot", "Pick a delivery slot"),
             ("faq:What is the return policy?", "Return policy")],
    "bank": [("block_card", "Block my card"), ("transactions", "Recent transactions"),
             ("dispute", "Dispute a charge"), ("branch_visit", "Book a branch visit"),
             ("faq:What are the debit card limits?", "Card limits")],
    "clinic": [("book_appointment", "Book an appointment"),
               ("my_appointments", "My appointments"),
               ("faq:What are the clinic timings and fees?", "Timings & fees"),
               ("faq:Do I need to fast before a blood test?", "Lab test prep")],
}


# ------------------------------------------------------------- helpers --
def fmt_day(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    return f"{d.strftime('%a')} {d.day} {d.strftime('%b')}"


def fmt_time(iso: str) -> str:
    d = datetime.fromisoformat(iso)
    h = d.hour % 12 or 12
    return f"{h}:{d.minute:02d} {'AM' if d.hour < 12 else 'PM'}"


def fmt_when(iso: str) -> str:
    return f"{fmt_day(iso)}, {fmt_time(iso)}"


def rupees(n: int | float) -> str:
    s = f"{int(n):,}"
    return f"₹{s}"


def time_picker(title: str, action: str, slots_by_day: dict[str, list[str]],
                prefix: str = "", per_day: int = 8) -> Widget:
    items = []
    for _day, slots in sorted(slots_by_day.items()):
        for s in slots[:per_day]:
            items.append(Item(id=f"{prefix}{s}", title=fmt_time(s), subtitle=fmt_day(s)))
    return Widget(type="time_picker", title=title, action=action, items=items)


def menu(business: str, title: str = "What would you like to do?") -> Widget:
    return quick("menu", *MENUS[business], title=title)


@dataclass
class Session:
    business: str
    customer: str
    history: list[tuple[str, str]] = field(default_factory=list)
    last_seen: float = field(default_factory=time.monotonic)


@dataclass
class Ctx:
    session: Session
    api: BusinessClient
    calls: list[str] = field(default_factory=list)

    @property
    def customer(self) -> str:
        return self.session.customer

    async def get(self, path: str, **params):
        self.calls.append(f"GET {path}")
        return await self.api.get(path, **params)

    async def post(self, path: str, body: dict | None = None):
        self.calls.append(f"POST {path}")
        return await self.api.post(path, body)

    async def delete(self, path: str):
        self.calls.append(f"DELETE {path}")
        return await self.api.delete(path)


Flow = Callable[[Ctx, str], Awaitable[Reply]]


# ================================================================ SHOP ==
STATUS_BADGE = {"packed": "Packed", "shipped": "Shipped", "delivered": "Delivered",
                "cancelled": "Cancelled"}


def order_items(orders: list[dict]) -> list[Item]:
    return [Item(id=o["id"], title=o["item"],
                 subtitle=f"{o['id']} · {rupees(o['amount'])} · ordered {fmt_day(o['placed'])}",
                 badge=STATUS_BADGE.get(o["status"], o["status"])) for o in orders]


async def shop_track(ctx: Ctx, text: str = "") -> Reply:
    orders = await ctx.get("/api/shop/orders", customer=ctx.customer)
    mentioned = next((o for o in orders if o["id"].lower() in text.lower()), None)
    if mentioned:
        return await shop_track_pick(ctx, mentioned["id"])
    active = [o for o in orders if o["status"] != "cancelled"]
    return Reply(text="Which order do you want to track?", widgets=[
        Widget(type="list_picker", title="Your orders", action="shop.track.pick",
               items=order_items(active))])


async def shop_track_pick(ctx: Ctx, order_id: str) -> Reply:
    o = await ctx.get(f"/api/shop/orders/{order_id}")
    rows = [("Item", o["item"]), ("Status", STATUS_BADGE.get(o["status"], o["status"])),
            ("Latest update", o["tracking"]), ("Courier", o["courier"])]
    if o["status"] == "delivered":
        text = f"Your {o['item']} was delivered on {fmt_day(o['eta'])}."
    elif o["status"] == "cancelled":
        text = "This order was cancelled."
    else:
        text = f"Your {o['item']} is on its way. Expected delivery: {fmt_day(o['eta'])}."
        rows.append(("Expected", fmt_day(o["eta"])))
    if o.get("slot"):
        rows.append(("Delivery slot", fmt_when(o["slot"])))
    follow = [("menu", "Main menu")]
    if o["status"] == "packed":
        follow.insert(0, ("cancel_order", "Cancel this order"))
    if o["status"] == "delivered":
        follow.insert(0, ("refund", "Return / refund"))
    if o.get("large") and o["status"] == "packed":
        follow.insert(0, ("delivery_slot", "Pick delivery slot"))
    return Reply(text=text, widgets=[
        Widget(type="card", title=f"Order {o['id']}", fields=rows), quick("menu", *follow)])


async def shop_cancel(ctx: Ctx, text: str = "") -> Reply:
    orders = await ctx.get("/api/shop/orders", customer=ctx.customer)
    cancellable = [o for o in orders if o["status"] == "packed"]
    if not cancellable:
        return Reply(text="None of your orders can be cancelled right now. Orders can only be "
                          "cancelled before they ship; for shipped orders you can refuse the "
                          "delivery or request a return after it arrives.",
                     widgets=[menu(ctx.session.business, "Anything else?")])
    return Reply(text="Orders can be cancelled for free until they ship. Which one should I "
                      "cancel?", widgets=[
        Widget(type="list_picker", title="Orders you can cancel", action="shop.cancel.pick",
               items=order_items(cancellable))])


async def shop_cancel_pick(ctx: Ctx, order_id: str) -> Reply:
    o = await ctx.get(f"/api/shop/orders/{order_id}")
    return Reply(text=f"Cancel **{o['item']}** ({o['id']}, {rupees(o['amount'])})? "
                      f"The refund goes back to your {o['payment']}.", widgets=[
        Widget(type="confirm", action="shop.cancel.confirm",
               items=[Item(id=f"{order_id}|yes", title="Yes, cancel it"),
                      Item(id=f"{order_id}|no", title="No, keep it")])])


async def shop_cancel_confirm(ctx: Ctx, value: str) -> Reply:
    order_id, choice = value.split("|", 1)
    if choice != "yes":
        return Reply(text="No problem, your order stays as it is.",
                     widgets=[menu(ctx.session.business, "Anything else?")])
    res = await ctx.post(f"/api/shop/orders/{order_id}/cancel")
    rows = [("Order", order_id), ("Status", "Cancelled")]
    if res.get("refund"):
        r = res["refund"]
        rows += [("Refund", f"{rupees(r['amount'])} · {r['id']}"), ("Refund to", r["method"])]
    return Reply(text="Done. Your order is cancelled and the refund has been started. UPI "
                      "refunds take 1-2 working days, cards 5-7.",
                 widgets=[Widget(type="card", title="Cancellation confirmed", fields=rows),
                          menu(ctx.session.business, "Anything else?")])


async def shop_refund(ctx: Ctx, text: str = "") -> Reply:
    refunds = await ctx.get("/api/shop/refunds", customer=ctx.customer)
    orders = await ctx.get("/api/shop/orders", customer=ctx.customer)
    widgets: list[Widget] = []
    if refunds:
        widgets.append(Widget(type="card", title="Your refunds", fields=[
            (f"{r['id']} ({r['order']})", f"{rupees(r['amount'])} · {r['status']}")
            for r in refunds]))
    refunded = {r["order"] for r in refunds}
    eligible = [o for o in orders if o["status"] == "delivered" and o["id"] not in refunded]
    if eligible:
        widgets.append(Widget(type="list_picker", title="Start a return", action="shop.refund.pick",
                              items=order_items(eligible)))
        msg = ("Here's where your refunds stand. " if refunds else "") + \
            "Pick a delivered item to return:"
    else:
        msg = "Here's where your refunds stand." if refunds else \
            "You have no delivered orders that can be returned right now."
        widgets.append(menu(ctx.session.business, "Anything else?"))
    return Reply(text=msg, widgets=widgets)


async def shop_refund_pick(ctx: Ctx, order_id: str) -> Reply:
    return Reply(text="What's the reason for the return?", widgets=[
        quick("shop.refund.reason", (f"{order_id}|Damaged item", "Damaged item"),
              (f"{order_id}|Wrong item delivered", "Wrong item"),
              (f"{order_id}|Size or fit issue", "Size / fit"),
              (f"{order_id}|No longer needed", "No longer needed"))])


async def shop_refund_reason(ctx: Ctx, value: str) -> Reply:
    order_id, reason = value.split("|", 1)
    r = await ctx.post(f"/api/shop/orders/{order_id}/refund", {"reason": reason})
    return Reply(text="Your return is booked. A courier will pick it up in 1-2 days, and the "
                      "refund is released once the item is picked up.",
                 widgets=[Widget(type="card", title="Return request", fields=[
                     ("Reference", r["id"]), ("Order", order_id), ("Amount", rupees(r["amount"])),
                     ("Reason", reason), ("Status", r["status"])]),
                     menu(ctx.session.business, "Anything else?")])


async def shop_slot(ctx: Ctx, text: str = "") -> Reply:
    orders = await ctx.get("/api/shop/orders", customer=ctx.customer)
    big = [o for o in orders if o.get("large") and o["status"] == "packed"]
    if not big:
        return Reply(text="Delivery slots are available for large items (TVs, furniture, "
                          "appliances) once they're packed. You don't have one right now.",
                     widgets=[menu(ctx.session.business, "Anything else?")])
    if len(big) == 1:
        return await shop_slot_pick(ctx, big[0]["id"])
    return Reply(text="Which order is this for?", widgets=[
        Widget(type="list_picker", action="shop.slot.pick", items=order_items(big))])


async def shop_slot_pick(ctx: Ctx, order_id: str) -> Reply:
    o = await ctx.get(f"/api/shop/orders/{order_id}")
    slots = await ctx.get("/api/shop/delivery-slots")
    return Reply(text=f"Pick a 2-hour delivery window for your {o['item']}:", widgets=[
        time_picker("Delivery slots", "shop.slot.time", slots, prefix=f"{order_id}|")])


async def shop_slot_time(ctx: Ctx, value: str) -> Reply:
    order_id, slot = value.split("|", 1)
    o = await ctx.post(f"/api/shop/orders/{order_id}/delivery-slot", {"slot": slot})
    return Reply(text=f"Booked. We'll deliver your {o['item']} on {fmt_when(slot)} "
                      "(2-hour window). You can change it up to 6 hours before.",
                 widgets=[Widget(type="card", title="Delivery slot confirmed", fields=[
                     ("Order", order_id), ("Slot", fmt_when(slot))]),
                     menu(ctx.session.business, "Anything else?")])


# ================================================================ BANK ==
async def bank_block(ctx: Ctx, text: str = "") -> Reply:
    cards = await ctx.get("/api/bank/cards", customer=ctx.customer)
    active = [c for c in cards if c["status"] == "active"]
    if not active:
        return Reply(text="All your cards are already blocked.",
                     widgets=[menu(ctx.session.business, "Anything else?")])
    return Reply(text="I'm sorry to hear that. Which card should I block?", widgets=[
        Widget(type="list_picker", title="Your cards", action="bank.block.pick",
               items=[Item(id=c["id"], title=f"{c['type']} •••• {c['last4']}",
                           badge="Active") for c in active])])


async def bank_block_pick(ctx: Ctx, card_id: str) -> Reply:
    cards = {c["id"]: c for c in await ctx.get("/api/bank/cards", customer=ctx.customer)}
    c = cards[card_id]
    return Reply(text=f"Blocking **{c['type']} •••• {c['last4']}** is permanent. A replacement "
                      "arrives in about 5 working days. Block it now?", widgets=[
        Widget(type="confirm", action="bank.block.confirm",
               items=[Item(id=f"{card_id}|yes", title="Yes, block it"),
                      Item(id=f"{card_id}|no", title="No, cancel")])])


async def bank_block_confirm(ctx: Ctx, value: str) -> Reply:
    card_id, choice = value.split("|", 1)
    if choice != "yes":
        return Reply(text="Okay, I haven't blocked anything. If you only misplaced the card, "
                          "you can use a temporary lock in the app.",
                     widgets=[menu(ctx.session.business, "Anything else?")])
    c = await ctx.post(f"/api/bank/cards/{card_id}/block")
    return Reply(text="Your card is blocked, so no new payments can go through. If you see a "
                      "transaction you didn't make, raise a dispute within 3 days.",
                 widgets=[Widget(type="card", title="Card blocked", fields=[
                     ("Card", f"{c['type']} •••• {c['last4']}"), ("Status", "Blocked"),
                     ("Replacement", c["replacement"])]),
                     quick("menu", ("dispute", "Dispute a transaction"), ("menu", "Main menu"))])


def tx_items(txs: list[dict], cards: dict[str, dict]) -> list[Item]:
    return [Item(id=t["id"], title=f"{t['merchant']}",
                 subtitle=f"{fmt_when(t['at'])} · card •••• {cards[t['card']]['last4']}",
                 badge=rupees(t["amount"])) for t in txs]


async def bank_transactions(ctx: Ctx, text: str = "") -> Reply:
    txs = await ctx.get("/api/bank/transactions", customer=ctx.customer, limit=5)
    return Reply(text="Here are your last 5 transactions:", widgets=[
        Widget(type="card", title="Recent transactions", fields=[
            (f"{t['merchant']} · {fmt_when(t['at'])}", rupees(t["amount"])) for t in txs]),
        quick("menu", ("dispute", "Dispute one of these"), ("block_card", "Block a card"),
              ("menu", "Main menu"))])


async def bank_dispute(ctx: Ctx, text: str = "") -> Reply:
    cards = {c["id"]: c for c in await ctx.get("/api/bank/cards", customer=ctx.customer)}
    txs = await ctx.get("/api/bank/transactions", customer=ctx.customer, limit=5)
    return Reply(text="Which transaction do you want to dispute?", widgets=[
        Widget(type="list_picker", title="Recent transactions", action="bank.dispute.pick",
               items=tx_items(txs, cards))])


async def bank_dispute_pick(ctx: Ctx, tx_id: str) -> Reply:
    return Reply(text="What went wrong with this transaction?", widgets=[
        quick("bank.dispute.reason", (f"{tx_id}|I did not make this transaction", "I didn't make it"),
              (f"{tx_id}|Charged twice", "Charged twice"),
              (f"{tx_id}|Paid but did not receive goods or service", "Didn't receive item"),
              (f"{tx_id}|Wrong amount charged", "Wrong amount"))])


async def bank_dispute_reason(ctx: Ctx, value: str) -> Reply:
    tx_id, reason = value.split("|", 1)
    d = await ctx.post("/api/bank/disputes", {"transaction": tx_id, "reason": reason})
    follow = [("menu", "Main menu")]
    note = ""
    if "did not make" in reason:
        follow.insert(0, ("block_card", "Block the card"))
        note = " Since you didn't make it, I'd also block the card now."
    return Reply(text="Your dispute is registered. A temporary credit is usually given within "
                      "10 working days while we investigate." + note,
                 widgets=[Widget(type="card", title="Dispute raised", fields=[
                     ("Reference", d["id"]), ("Merchant", d["merchant"]),
                     ("Amount", rupees(d["amount"])), ("Reason", reason), ("Status", d["status"])]),
                     quick("menu", *follow)])


async def bank_visit(ctx: Ctx, text: str = "") -> Reply:
    branches = await ctx.get("/api/bank/branches")
    return Reply(text="Which branch would you like to visit?", widgets=[
        Widget(type="list_picker", title="Branches", action="bank.visit.branch",
               items=[Item(id=b["id"], title=b["name"], subtitle=b["city"]) for b in branches])])


async def bank_visit_branch(ctx: Ctx, branch_id: str) -> Reply:
    return Reply(text="What's the visit for?", widgets=[
        quick("bank.visit.purpose", (f"{branch_id}|Account opening", "Account opening"),
              (f"{branch_id}|KYC update", "KYC update"), (f"{branch_id}|Loan enquiry", "Loan"),
              (f"{branch_id}|Locker", "Locker"))])


async def bank_visit_purpose(ctx: Ctx, value: str) -> Reply:
    branch_id, purpose = value.split("|", 1)
    slots = await ctx.get(f"/api/bank/branches/{branch_id}/slots")
    return Reply(text="Pick a 30-minute slot:", widgets=[
        time_picker("Available slots", "bank.visit.time", slots,
                    prefix=f"{branch_id}|{purpose}|")])


async def bank_visit_time(ctx: Ctx, value: str) -> Reply:
    branch_id, purpose, slot = value.split("|", 2)
    v = await ctx.post("/api/bank/visits", {"customer": ctx.customer, "branch": branch_id,
                                            "slot": slot, "purpose": purpose})
    return Reply(text="Your visit is booked. Please bring an original ID proof and address "
                      "proof.", widgets=[Widget(type="card", title="Branch visit booked", fields=[
                          ("Reference", v["id"]), ("Branch", v["branch_name"]),
                          ("When", fmt_when(slot)), ("Purpose", purpose)]),
                          menu(ctx.session.business, "Anything else?")])


# ============================================================== CLINIC ==
SPECIALTY_HINTS = {"heart": "Cardio", "cardio": "Cardio", "skin": "Derma", "derma": "Derma",
                   "child": "Paed", "kid": "Paed", "paed": "Paed", "pediatric": "Paed",
                   "bone": "Ortho", "joint": "Ortho", "ortho": "Ortho", "knee": "Ortho",
                   "fever": "General", "cold": "General", "general": "General"}


async def clinic_book(ctx: Ctx, text: str = "") -> Reply:
    spec = next((v for k, v in SPECIALTY_HINTS.items() if k in text.lower()), None)
    docs = await ctx.get("/api/clinic/doctors", **({"specialty": spec} if spec else {}))
    if not docs:
        docs = await ctx.get("/api/clinic/doctors")
    lead = f"Here are our {docs[0]['specialty'].lower()}s." if spec and len(docs) < 5 else \
        "Which doctor would you like to see?"
    return Reply(text=lead, widgets=[
        Widget(type="list_picker", title="Doctors", action="clinic.book.doctor",
               items=[Item(id=d["id"], title=d["name"], subtitle=d["specialty"],
                           badge=rupees(d["fee"])) for d in docs])])


async def clinic_book_doctor(ctx: Ctx, doctor_id: str) -> Reply:
    slots = await ctx.get(f"/api/clinic/doctors/{doctor_id}/slots")
    return Reply(text="Pick a time:", widgets=[
        time_picker("Available slots", "clinic.book.time", slots, prefix=f"{doctor_id}|")])


async def clinic_book_time(ctx: Ctx, value: str) -> Reply:
    doctor_id, slot = value.split("|", 1)
    a = await ctx.post("/api/clinic/appointments",
                       {"customer": ctx.customer, "doctor": doctor_id, "slot": slot})
    return Reply(text="You're booked. Please arrive 10 minutes early with any previous "
                      "prescriptions.", widgets=[Widget(type="card", title="Appointment confirmed",
                                                        fields=[("Reference", a["id"]),
                                                                ("Doctor", a["doctor_name"]),
                                                                ("When", fmt_when(slot))]),
                                                 menu(ctx.session.business, "Anything else?")])


async def clinic_mine(ctx: Ctx, text: str = "") -> Reply:
    appts = await ctx.get("/api/clinic/appointments", customer=ctx.customer)
    if not appts:
        return Reply(text="You have no upcoming appointments.", widgets=[
            quick("menu", ("book_appointment", "Book one"), ("menu", "Main menu"))])
    return Reply(text="Your upcoming appointments. Pick one to cancel or reschedule:", widgets=[
        Widget(type="list_picker", title="Upcoming", action="clinic.mine.pick",
               items=[Item(id=a["id"], title=a["doctor_name"], subtitle=fmt_when(a["at"]),
                           badge=a["id"]) for a in appts])])


async def clinic_mine_pick(ctx: Ctx, appt_id: str) -> Reply:
    return Reply(text="What would you like to do?", widgets=[
        quick("clinic.mine.do", (f"{appt_id}|reschedule", "Reschedule"),
              (f"{appt_id}|cancel", "Cancel appointment"), ("|keep", "Keep it"))])


async def clinic_mine_do(ctx: Ctx, value: str) -> Reply:
    appt_id, what = value.split("|", 1)
    if what == "keep":
        return Reply(text="Great, see you then!", widgets=[menu(ctx.session.business,
                                                                "Anything else?")])
    appts = {a["id"]: a for a in await ctx.get("/api/clinic/appointments",
                                                customer=ctx.customer)}
    a = appts[appt_id]
    if what == "cancel":
        await ctx.delete(f"/api/clinic/appointments/{appt_id}")
        return Reply(text=f"Your appointment with {a['doctor_name']} on {fmt_when(a['at'])} is "
                          "cancelled. No charge, since it's more than 2 hours away.",
                     widgets=[quick("menu", ("book_appointment", "Book a new one"),
                                    ("menu", "Main menu"))])
    slots = await ctx.get(f"/api/clinic/doctors/{a['doctor']}/slots")
    return Reply(text=f"Pick a new time with {a['doctor_name']}:", widgets=[
        time_picker("Available slots", "clinic.mine.newtime", slots,
                    prefix=f"{appt_id}|{a['doctor']}|")])


async def clinic_mine_newtime(ctx: Ctx, value: str) -> Reply:
    appt_id, doctor_id, slot = value.split("|", 2)
    # Book the new slot first, then release the old one, so a failure never leaves the
    # patient with no appointment.
    new = await ctx.post("/api/clinic/appointments",
                         {"customer": ctx.customer, "doctor": doctor_id, "slot": slot})
    await ctx.delete(f"/api/clinic/appointments/{appt_id}")
    return Reply(text="Rescheduled.", widgets=[Widget(type="card", title="Appointment moved",
                                                      fields=[("Reference", new["id"]),
                                                              ("Doctor", new["doctor_name"]),
                                                              ("New time", fmt_when(slot))]),
                                               menu(ctx.session.business, "Anything else?")])


# ============================================================ routing ==
START: dict[str, dict[str, Flow]] = {
    "shop": {"track_order": shop_track, "cancel_order": shop_cancel, "refund": shop_refund,
             "delivery_slot": shop_slot},
    "bank": {"block_card": bank_block, "transactions": bank_transactions,
             "dispute": bank_dispute, "branch_visit": bank_visit},
    "clinic": {"book_appointment": clinic_book, "my_appointments": clinic_mine},
}

ACTIONS: dict[str, Flow] = {
    "shop.track.pick": shop_track_pick, "shop.cancel.pick": shop_cancel_pick,
    "shop.cancel.confirm": shop_cancel_confirm, "shop.refund.pick": shop_refund_pick,
    "shop.refund.reason": shop_refund_reason, "shop.slot.pick": shop_slot_pick,
    "shop.slot.time": shop_slot_time,
    "bank.block.pick": bank_block_pick, "bank.block.confirm": bank_block_confirm,
    "bank.dispute.pick": bank_dispute_pick, "bank.dispute.reason": bank_dispute_reason,
    "bank.visit.branch": bank_visit_branch, "bank.visit.purpose": bank_visit_purpose,
    "bank.visit.time": bank_visit_time,
    "clinic.book.doctor": clinic_book_doctor, "clinic.book.time": clinic_book_time,
    "clinic.mine.pick": clinic_mine_pick, "clinic.mine.do": clinic_mine_do,
    "clinic.mine.newtime": clinic_mine_newtime,
}


ACTION_INTENT = {"track": "track_order", "cancel": "cancel_order", "refund": "refund",
                 "slot": "delivery_slot", "block": "block_card", "dispute": "dispute",
                 "visit": "branch_visit", "book": "book_appointment", "mine": "my_appointments"}


class Engine:
    def __init__(self, router: LLMRouter, kbs: dict[str, KnowledgeBase],
                 api: BusinessClient) -> None:
        self.router = router
        self.kbs = kbs
        self.api = api

    def greeting(self, business: str) -> Reply:
        return Reply(text=f"Hi! I'm the {NAMES[business]} assistant. I can look up and change "
                          "things for you, or answer questions from our help centre.",
                     intent="greeting", widgets=[menu(business)])

    async def handoff(self, ctx: Ctx, reason: str, text: str | None = None) -> Reply:
        try:
            t = await ctx.post("/api/handoff", {
                "business": ctx.session.business, "customer": ctx.customer, "reason": reason,
                "transcript": [{"role": r, "text": m} for r, m in ctx.session.history[-10:]]})
        except BusinessAPIError:
            t = None
        msg = text or "I'm connecting you to the owner now."
        if t:
            msg += f" Your ticket is **{t['id']}**; a team member will reply here shortly."
        return Reply(text=msg, intent="human", handoff=t,
                     widgets=[menu(ctx.session.business, "Meanwhile, I can still help with:")])

    async def faq(self, ctx: Ctx, question: str) -> Reply:
        kb = self.kbs[ctx.session.business]
        ans = await kb.answer(question, self.router, ctx.session.history[:-1])
        if not ans.found:
            return Reply(text="I couldn't find that in our help centre. Would you like me to "
                              "connect you to a person?", intent="faq",
                         widgets=[quick("menu", ("human", "Talk to a human"),
                                        ("menu", "Show options"))])
        if ans.provider is None and self.router.providers:
            # All free LLMs failed: share the closest article and hand off to a human.
            r = await self.handoff(
                ctx, "AI assistant unavailable",
                "Our AI assistant is busy right now, so here is the closest help article:\n\n"
                f"> {ans.text}\n\nI'm also connecting you to the owner.")
            r.sources = ans.sources
            r.intent = "faq"
            return r
        if ans.provider is None:
            # Running without any LLM key configured: answer with the excerpt only.
            return Reply(text=f"From our help centre:\n\n> {ans.text}", intent="faq",
                         sources=ans.sources,
                         widgets=[quick("menu", ("human", "Talk to a human"),
                                        ("menu", "Show options"))])
        return Reply(text=ans.text, intent="faq", provider=ans.provider, sources=ans.sources)

    async def handle(self, session: Session, message: str | None,
                     action: tuple[str, str] | None) -> Reply:
        ctx = Ctx(session=session, api=self.api)
        try:
            reply = await self._route(ctx, message, action)
        except BusinessAPIError as exc:
            if exc.status >= 500:
                reply = await self.handoff(
                    ctx, f"business API error: {exc.detail}",
                    "I couldn't reach our system just now, so I'm connecting you to the owner.")
            else:
                reply = Reply(text=f"Sorry, that didn't work: {exc.detail}.",
                              widgets=[menu(session.business, "What would you like to do?")])
        except (KeyError, ValueError):
            reply = Reply(text="That option has expired. Let's start again.",
                          widgets=[menu(session.business)])
        reply.api_calls = ctx.calls
        session.history.append(("assistant", reply.text))
        return reply

    async def _route(self, ctx: Ctx, message: str | None,
                     action: tuple[str, str] | None) -> Reply:
        biz = ctx.session.business
        if action:
            name, value = action
            if name == "menu":  # quick reply that starts a flow or asks an FAQ
                if value == "menu":
                    return Reply(text="Sure, here's what I can do:", widgets=[menu(biz)])
                if value.startswith("faq:"):
                    q = value[4:]
                    return await self.faq(ctx, q)
                if value == "human":
                    return await self.handoff(ctx, "customer asked for a human")
                flow = START[biz].get(value)
                if flow is None:
                    raise KeyError(value)
                r = await flow(ctx, "")
                r.intent = value
                return r
            if not name.startswith(f"{biz}."):
                raise KeyError(name)
            r = await ACTIONS[name](ctx, value)
            r.intent = ACTION_INTENT.get(name.split(".")[1], name.split(".")[1])
            return r

        text = (message or "").strip()
        intent, provider = await classify(biz, text, self.router)
        if intent == "greeting":
            return self.greeting(biz)
        if intent == "human":
            return await self.handoff(ctx, "customer asked for a human")
        if intent in START[biz]:
            r = await START[biz][intent](ctx, text)
            r.intent = intent
            r.provider = provider
            return r
        return await self.faq(ctx, text)
