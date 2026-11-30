"""Mock business REST APIs (shop, bank, clinic + human handoff).

The chatbot talks to these over HTTP through ``BusinessClient``, exactly as it
would talk to a company's real order / card / appointment systems. Point
BUSINESS_API_BASE at real services and the bot code does not change.
"""
from __future__ import annotations

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

from .store import get_store, now

router = APIRouter(prefix="/api", tags=["business APIs"])


def _404(what: str):
    raise HTTPException(status_code=404, detail=f"{what} not found")


# ------------------------------------------------------------------ shop --
@router.get("/shop/orders")
def list_orders(customer: str):
    s = get_store()
    return sorted((o for o in s.orders.values() if o["customer"] == customer),
                  key=lambda o: o["placed"], reverse=True)


@router.get("/shop/orders/{order_id}")
def get_order(order_id: str):
    return get_store().orders.get(order_id) or _404("order")


@router.post("/shop/orders/{order_id}/cancel")
def cancel_order(order_id: str):
    s = get_store()
    with s.lock:
        o = s.orders.get(order_id) or _404("order")
        if o["status"] in ("shipped", "delivered", "cancelled"):
            raise HTTPException(409, f"order is already {o['status']} and cannot be cancelled")
        o["status"] = "cancelled"
        o["tracking"] = "Cancelled by customer"
        refund = None
        if o["payment"] != "COD":
            rid = s.new_id("RF")
            refund = s.refunds[rid] = {"id": rid, "order": order_id, "amount": o["amount"],
                                       "status": "initiated", "method": o["payment"],
                                       "created": now().isoformat()}
    return {"order": o, "refund": refund}


class RefundIn(BaseModel):
    reason: str = Field(min_length=2, max_length=200)


@router.post("/shop/orders/{order_id}/refund")
def request_refund(order_id: str, body: RefundIn):
    s = get_store()
    with s.lock:
        o = s.orders.get(order_id) or _404("order")
        if o["status"] != "delivered":
            raise HTTPException(409, "refunds can be requested only for delivered orders")
        if any(r["order"] == order_id for r in s.refunds.values()):
            raise HTTPException(409, "a refund already exists for this order")
        rid = s.new_id("RF")
        r = s.refunds[rid] = {"id": rid, "order": order_id, "amount": o["amount"],
                              "status": "pickup scheduled", "reason": body.reason,
                              "method": o["payment"], "created": now().isoformat()}
    return r


@router.get("/shop/refunds")
def list_refunds(customer: str):
    s = get_store()
    mine = {o["id"] for o in s.orders.values() if o["customer"] == customer}
    return [r for r in s.refunds.values() if r["order"] in mine]


@router.get("/shop/delivery-slots")
def delivery_slots():
    return get_store().delivery_slots


class SlotIn(BaseModel):
    slot: str


@router.post("/shop/orders/{order_id}/delivery-slot")
def set_delivery_slot(order_id: str, body: SlotIn):
    s = get_store()
    with s.lock:
        o = s.orders.get(order_id) or _404("order")
        if not o.get("large"):
            raise HTTPException(409, "delivery slots are only for large items")
        if o["status"] not in ("packed",):
            raise HTTPException(409, f"slot cannot be changed when order is {o['status']}")
        day = body.slot[:10]
        if body.slot not in s.delivery_slots.get(day, []):
            raise HTTPException(409, "slot is no longer available")
        o["slot"] = body.slot
        o["tracking"] = "Delivery slot booked"
    return o


# ------------------------------------------------------------------ bank --
@router.get("/bank/cards")
def list_cards(customer: str):
    return [c for c in get_store().cards.values() if c["customer"] == customer]


@router.post("/bank/cards/{card_id}/block")
def block_card(card_id: str):
    s = get_store()
    with s.lock:
        c = s.cards.get(card_id) or _404("card")
        if c["status"] == "blocked":
            raise HTTPException(409, "card is already blocked")
        c["status"] = "blocked"
        c["replacement"] = "dispatching in 5 working days"
    return c


@router.get("/bank/transactions")
def list_transactions(customer: str, limit: int = 5):
    s = get_store()
    mine = {c["id"] for c in s.cards.values() if c["customer"] == customer}
    tx = [t for t in s.transactions if t["card"] in mine]
    return sorted(tx, key=lambda t: t["at"], reverse=True)[:limit]


class DisputeIn(BaseModel):
    transaction: str
    reason: str = Field(min_length=2, max_length=200)


@router.post("/bank/disputes")
def raise_dispute(body: DisputeIn):
    s = get_store()
    with s.lock:
        t = next((t for t in s.transactions if t["id"] == body.transaction), None) or _404(
            "transaction")
        if any(d["transaction"] == t["id"] for d in s.disputes.values()):
            raise HTTPException(409, "a dispute already exists for this transaction")
        did = s.new_id("DSP")
        d = s.disputes[did] = {"id": did, "transaction": t["id"], "amount": t["amount"],
                               "merchant": t["merchant"], "reason": body.reason,
                               "status": "under review", "created": now().isoformat()}
    return d


@router.get("/bank/branches")
def list_branches():
    return list(get_store().branches.values())


@router.get("/bank/branches/{branch_id}/slots")
def branch_slots(branch_id: str):
    s = get_store()
    return s.branch_slots.get(branch_id) or _404("branch")


class VisitIn(BaseModel):
    customer: str
    branch: str
    slot: str
    purpose: str = "General"


@router.post("/bank/visits")
def book_visit(body: VisitIn):
    s = get_store()
    with s.lock:
        slots = s.branch_slots.get(body.branch) or _404("branch")
        day = slots.get(body.slot[:10], [])
        if body.slot not in day:
            raise HTTPException(409, "slot is no longer available")
        day.remove(body.slot)
        vid = s.new_id("VST")
        v = s.visits[vid] = {"id": vid, **body.model_dump(),
                             "branch_name": s.branches[body.branch]["name"]}
    return v


# ---------------------------------------------------------------- clinic --
@router.get("/clinic/doctors")
def list_doctors(specialty: str | None = None):
    docs = list(get_store().doctors.values())
    if specialty:
        docs = [d for d in docs if specialty.lower() in d["specialty"].lower()]
    return docs


@router.get("/clinic/doctors/{doctor_id}/slots")
def doctor_slots(doctor_id: str):
    return get_store().doctor_slots.get(doctor_id) or _404("doctor")


@router.get("/clinic/appointments")
def list_appointments(customer: str):
    s = get_store()
    out = []
    for a in s.appointments.values():
        if a["customer"] == customer and a["status"] == "booked":
            out.append({**a, "doctor_name": s.doctors[a["doctor"]]["name"]})
    return sorted(out, key=lambda a: a["at"])


class AppointmentIn(BaseModel):
    customer: str
    doctor: str
    slot: str


@router.post("/clinic/appointments")
def book_appointment(body: AppointmentIn):
    s = get_store()
    with s.lock:
        slots = s.doctor_slots.get(body.doctor) or _404("doctor")
        day = slots.get(body.slot[:10], [])
        if body.slot not in day:
            raise HTTPException(409, "slot is no longer available")
        day.remove(body.slot)
        aid = s.new_id("APT")
        a = s.appointments[aid] = {"id": aid, "customer": body.customer, "doctor": body.doctor,
                                   "at": body.slot, "status": "booked"}
    return {**a, "doctor_name": s.doctors[body.doctor]["name"]}


@router.delete("/clinic/appointments/{appointment_id}")
def cancel_appointment(appointment_id: str):
    s = get_store()
    with s.lock:
        a = s.appointments.get(appointment_id) or _404("appointment")
        if a["status"] != "booked":
            raise HTTPException(409, f"appointment is {a['status']}")
        a["status"] = "cancelled"
        # Give the slot back.
        s.doctor_slots[a["doctor"]].setdefault(a["at"][:10], []).append(a["at"])
        s.doctor_slots[a["doctor"]][a["at"][:10]].sort()
    return a


# -------------------------------------------------------------- handoff --
class HandoffIn(BaseModel):
    business: str
    customer: str
    reason: str
    transcript: list[dict] = []


@router.post("/handoff")
def create_handoff(body: HandoffIn):
    s = get_store()
    with s.lock:
        tid = s.new_id("TKT")
        t = s.handoffs[tid] = {"id": tid, **body.model_dump(), "status": "waiting for agent",
                               "created": now().isoformat()}
    return t


@router.get("/handoff")
def list_handoffs():
    return list(get_store().handoffs.values())
