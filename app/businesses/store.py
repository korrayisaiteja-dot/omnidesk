"""In-memory demo data for the three businesses.

This stands in for a real database behind the business APIs. Everything is
regenerated relative to "today" when the app starts, so dates stay realistic.
"""
from __future__ import annotations

import itertools
import threading
from datetime import date, datetime, time, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))
DEMO_CUSTOMER = {"shop": "C1001", "bank": "C2001", "clinic": "C3001"}


def now() -> datetime:
    return datetime.now(IST)


def _slots(day: date, start_h: int, end_h: int, step_min: int, skip: set[int]) -> list[str]:
    out = []
    t = datetime.combine(day, time(start_h), IST)
    end = datetime.combine(day, time(end_h), IST)
    i = 0
    while t < end:
        if i not in skip:
            out.append(t.isoformat())
        t += timedelta(minutes=step_min)
        i += 1
    return out


def _next_days(n: int, skip_sunday: bool = True) -> list[date]:
    d, out = now().date(), []
    while len(out) < n:
        d += timedelta(days=1)
        if skip_sunday and d.weekday() == 6:
            continue
        out.append(d)
    return out


class Store:
    def __init__(self) -> None:
        self.lock = threading.Lock()
        self._ids = itertools.count(1)
        today = now().date()
        days = _next_days(3)

        # ---------------- shop ----------------
        self.orders = {
            "NM-48213": {"id": "NM-48213", "customer": "C1001", "item": "Wireless earbuds (ANC)",
                         "amount": 1499, "status": "shipped", "payment": "UPI",
                         "placed": (today - timedelta(days=2)).isoformat(),
                         "eta": (today + timedelta(days=1)).isoformat(), "courier": "BlueDart",
                         "tracking": "Out from Bengaluru hub", "large": False},
            "NM-48377": {"id": "NM-48377", "customer": "C1001", "item": "Cotton bedsheet set (king)",
                         "amount": 899, "status": "packed", "payment": "Card",
                         "placed": (today - timedelta(days=1)).isoformat(),
                         "eta": (today + timedelta(days=3)).isoformat(), "courier": "Delhivery",
                         "tracking": "Packed, waiting for pickup", "large": False},
            "NM-48402": {"id": "NM-48402", "customer": "C1001", "item": "43-inch 4K smart TV",
                         "amount": 26990, "status": "packed", "payment": "Card EMI",
                         "placed": today.isoformat(),
                         "eta": (today + timedelta(days=2)).isoformat(), "courier": "NovaMart Express",
                         "tracking": "Packed, choose a delivery slot", "large": True,
                         "slot": None},
            "NM-47950": {"id": "NM-47950", "customer": "C1001", "item": "Running shoes (UK 9)",
                         "amount": 2299, "status": "delivered", "payment": "UPI",
                         "placed": (today - timedelta(days=6)).isoformat(),
                         "eta": (today - timedelta(days=3)).isoformat(), "courier": "Ekart",
                         "tracking": "Delivered", "large": False},
        }
        self.refunds: dict[str, dict] = {}
        self.delivery_slots = {
            d.isoformat(): _slots(d, 9, 21, 120, skip={2} if d == days[0] else set())
            for d in days
        }

        # ---------------- bank ----------------
        self.cards = {
            "CARD-4417": {"id": "CARD-4417", "customer": "C2001", "type": "Debit (Visa)",
                          "last4": "4417", "status": "active"},
            "CARD-9032": {"id": "CARD-9032", "customer": "C2001", "type": "Credit (RuPay)",
                          "last4": "9032", "status": "active"},
        }
        base = now().replace(minute=0, second=0, microsecond=0)
        self.transactions = [
            {"id": "TXN-7781", "card": "CARD-4417", "merchant": "Swiggy", "amount": 412,
             "at": (base - timedelta(hours=5)).isoformat()},
            {"id": "TXN-7779", "card": "CARD-4417", "merchant": "Unknown merchant (PAYU*XYZ)",
             "amount": 7999, "at": (base - timedelta(hours=9)).isoformat()},
            {"id": "TXN-7764", "card": "CARD-9032", "merchant": "Indian Oil, Koramangala",
             "amount": 2000, "at": (base - timedelta(days=1)).isoformat()},
            {"id": "TXN-7740", "card": "CARD-4417", "merchant": "Amazon Pay", "amount": 1249,
             "at": (base - timedelta(days=2)).isoformat()},
            {"id": "TXN-7712", "card": "CARD-9032", "merchant": "BookMyShow", "amount": 640,
             "at": (base - timedelta(days=3)).isoformat()},
        ]
        self.disputes: dict[str, dict] = {}
        self.branches = {
            "BR-KOR": {"id": "BR-KOR", "name": "Koramangala branch", "city": "Bengaluru"},
            "BR-WHF": {"id": "BR-WHF", "name": "Whitefield branch", "city": "Bengaluru"},
            "BR-HSR": {"id": "BR-HSR", "name": "HSR Layout branch", "city": "Bengaluru"},
        }
        self.branch_slots = {
            b: {d.isoformat(): _slots(d, 10, 16, 30, skip={1, 4} if b == "BR-KOR" else {3})
                for d in _next_days(3)}
            for b in self.branches
        }
        self.visits: dict[str, dict] = {}

        # ---------------- clinic ----------------
        self.doctors = {
            "DR-01": {"id": "DR-01", "name": "Dr. Ananya Rao", "specialty": "General physician",
                      "fee": 500},
            "DR-02": {"id": "DR-02", "name": "Dr. Vikram Shetty", "specialty": "Cardiologist",
                      "fee": 800},
            "DR-03": {"id": "DR-03", "name": "Dr. Meera Iyer", "specialty": "Dermatologist",
                      "fee": 800},
            "DR-04": {"id": "DR-04", "name": "Dr. Arjun Menon", "specialty": "Orthopaedic",
                      "fee": 800},
            "DR-05": {"id": "DR-05", "name": "Dr. Fatima Khan", "specialty": "Paediatrician",
                      "fee": 800},
        }
        self.doctor_slots = {
            doc: {d.isoformat(): _slots(d, 9, 13, 20, skip={i % 3, 5}) for d in _next_days(3)}
            for i, doc in enumerate(self.doctors)
        }
        first_day = _next_days(1)[0]
        self.appointments = {
            "APT-3301": {"id": "APT-3301", "customer": "C3001", "doctor": "DR-01",
                         "at": datetime.combine(first_day, time(17, 0), IST).isoformat(),
                         "status": "booked"},
        }

        # ---------------- shared ----------------
        self.handoffs: dict[str, dict] = {}

    def new_id(self, prefix: str) -> str:
        return f"{prefix}-{5000 + next(self._ids)}"


STORE = Store()


def reset_store() -> Store:
    global STORE
    STORE = Store()
    return STORE


def get_store() -> Store:
    return STORE
