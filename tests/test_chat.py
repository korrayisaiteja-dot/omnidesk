"""End-to-end conversations through the /chat API (no network, fake LLMs)."""
from conftest import failing, fake
from fastapi.testclient import TestClient

from app.config import Settings
from app.llm import LLMRouter
from app.main import create_app


def client(router: LLMRouter | None = None) -> TestClient:
    return TestClient(create_app(Settings(), router=router or LLMRouter()))


class Chat:
    def __init__(self, c: TestClient, business: str):
        self.c, self.b, self.sid = c, business, f"test-{business}"

    def say(self, text: str) -> dict:
        r = self.c.post("/chat", json={"session_id": self.sid, "business": self.b,
                                       "message": text})
        assert r.status_code == 200, r.text
        return r.json()

    def pick(self, name: str, value: str) -> dict:
        r = self.c.post("/chat", json={"session_id": self.sid, "business": self.b,
                                       "action": {"name": name, "value": value}})
        assert r.status_code == 200, r.text
        return r.json()


def widget(reply: dict, kind: str) -> dict:
    return next(w for w in reply["widgets"] if w["type"] == kind)


def test_greeting_shows_menu():
    with client() as c:
        r = Chat(c, "shop").say("hi")
        assert r["intent"] == "greeting"
        assert widget(r, "quick_replies")["items"][0]["id"] == "track_order"


def test_shop_cancel_flow_calls_api_and_refunds():
    with client() as c:
        chat = Chat(c, "shop")
        r = chat.say("I want to cancel my order")
        picker = widget(r, "list_picker")
        assert r["api_calls"] == ["GET /api/shop/orders"]
        assert {i["id"] for i in picker["items"]} == {"NM-48377", "NM-48402"}  # only packed
        r = chat.pick("shop.cancel.pick", "NM-48377")
        assert widget(r, "confirm")["action"] == "shop.cancel.confirm"
        r = chat.pick("shop.cancel.confirm", "NM-48377|yes")
        assert r["api_calls"] == ["POST /api/shop/orders/NM-48377/cancel"]
        assert ("Status", "Cancelled") in [tuple(f) for f in widget(r, "card")["fields"]]
        # The API really changed: order shows as cancelled.
        assert c.get("/api/shop/orders/NM-48377").json()["status"] == "cancelled"


def test_shipped_order_cannot_be_cancelled_via_api():
    with client() as c:
        r = c.post("/api/shop/orders/NM-48213/cancel")
        assert r.status_code == 409


def test_delivery_time_picker_books_slot():
    with client() as c:
        chat = Chat(c, "shop")
        r = chat.say("choose a delivery slot for my TV")
        tp = widget(r, "time_picker")
        slot = tp["items"][0]["id"]
        r = chat.pick("shop.slot.time", slot)
        assert r["intent"] == "delivery_slot"
        assert c.get("/api/shop/orders/NM-48402").json()["slot"] == slot.split("|", 1)[1]


def test_refund_flow_with_reason_picker():
    with client() as c:
        chat = Chat(c, "shop")
        r = chat.say("I want to return an item")
        assert [i["id"] for i in widget(r, "list_picker")["items"]] == ["NM-47950"]
        r = chat.pick("shop.refund.pick", "NM-47950")
        r = chat.pick("shop.refund.reason", "NM-47950|Damaged item")
        assert widget(r, "card")["title"] == "Return request"


def test_bank_block_and_dispute():
    with client() as c:
        chat = Chat(c, "bank")
        r = chat.say("I lost my card")
        assert widget(r, "list_picker")["action"] == "bank.block.pick"
        r = chat.pick("bank.block.confirm", "CARD-4417|yes")
        assert c.get("/api/bank/cards", params={"customer": "C2001"}).json()[0]["status"] == "blocked"
        r = chat.say("I want to dispute a charge")
        r = chat.pick("bank.dispute.reason", "TXN-7779|I did not make this transaction")
        fields = dict(tuple(f) for f in widget(r, "card")["fields"])
        assert fields["Amount"] == "₹7,999" and fields["Reference"].startswith("DSP-")


def test_bank_branch_visit_three_step_picker():
    with client() as c:
        chat = Chat(c, "bank")
        chat.say("book a branch visit")
        r = chat.pick("bank.visit.branch", "BR-HSR")
        r = chat.pick("bank.visit.purpose", "BR-HSR|KYC update")
        slot = widget(r, "time_picker")["items"][0]["id"]
        r = chat.pick("bank.visit.time", slot)
        assert widget(r, "card")["title"] == "Branch visit booked"


def test_clinic_book_then_reschedule():
    with client() as c:
        chat = Chat(c, "clinic")
        r = chat.say("I need a heart specialist")
        assert [i["id"] for i in widget(r, "list_picker")["items"]] == ["DR-02"]
        r = chat.pick("clinic.book.doctor", "DR-02")
        first = widget(r, "time_picker")["items"][0]["id"]
        r = chat.pick("clinic.book.time", first)
        appt = dict(tuple(f) for f in widget(r, "card")["fields"])["Reference"]
        r = chat.pick("clinic.mine.do", f"{appt}|reschedule")
        new_slot = widget(r, "time_picker")["items"][0]["id"]
        r = chat.pick("clinic.mine.newtime", new_slot)
        mine = c.get("/api/clinic/appointments", params={"customer": "C3001"}).json()
        assert appt not in {a["id"] for a in mine}  # old one released
        assert len(mine) == 2  # seeded appointment + the rescheduled one


def test_faq_answer_from_llm_with_sources():
    with client(LLMRouter.from_models([("gemini", fake("Branches open 9:30 AM to 4:30 PM [1]."))])) as c:
        r = Chat(c, "bank").say("what are the branch timings?")
        assert r["intent"] == "faq" and r["provider"] == "gemini"
        assert r["sources"][0]["source"] == "accounts-and-branches.md"


def test_all_llms_down_hands_off_to_owner():
    with client(LLMRouter.from_models([("gemini", failing()), ("groq", failing())])) as c:
        r = Chat(c, "shop").say("what is the return window for phones?")
        assert r["handoff"]["id"].startswith("TKT-")
        assert "connecting you to the owner" in r["text"]
        assert "7-day" in r["text"]  # still shares the help article
        assert len(c.get("/api/handoff").json()) == 1


def test_human_request_creates_ticket_with_transcript():
    with client() as c:
        chat = Chat(c, "clinic")
        chat.say("hello")
        r = chat.say("I want to talk to a real person")
        assert r["intent"] == "human"
        t = c.get("/api/handoff").json()[0]
        assert t["business"] == "clinic" and t["transcript"][-1]["text"].startswith("I want")


def test_stale_or_foreign_action_is_rejected_gracefully():
    with client() as c:
        r = Chat(c, "shop").pick("bank.block.confirm", "CARD-4417|yes")
        assert "expired" in r["text"]
        assert c.get("/api/bank/cards", params={"customer": "C2001"}).json()[0]["status"] == "active"


def test_api_conflict_is_explained_to_user():
    with client() as c:
        chat = Chat(c, "shop")
        chat.pick("shop.cancel.confirm", "NM-48377|yes")
        r = chat.pick("shop.cancel.confirm", "NM-48377|yes")  # double click
        assert "cannot be cancelled" in r["text"]


def test_sessions_are_separate_per_business():
    with client() as c:
        Chat(c, "shop").say("hi")
        r = Chat(c, "bank").say("hi")
        assert "Kaveri Bank" in r["text"]


def test_status_and_ui():
    with client() as c:
        s = c.get("/status").json()
        assert s["retrieval"] == "bm25" and s["knowledge_chunks"]["shop"] > 5
        assert "OmniDesk" in c.get("/").text
        assert "Picker gallery" in c.get("/pickers").text
        js = c.get("/static/pickers/pickers.js").text
        assert "export function renderWidget" in js
        assert c.get("/static/js/client.js").status_code == 200
        assert c.get("/static/pickers/pickers.css").status_code == 200
