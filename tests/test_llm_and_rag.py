import asyncio

from conftest import failing, fake
from langchain_core.messages import HumanMessage

from app.config import Settings
from app.intents import classify, match_rules
from app.llm import LLMRouter
from app.rag import KnowledgeBase, tokenize


def run(coro):
    return asyncio.run(coro)


def kb(name="shop"):
    return KnowledgeBase("NovaMart", Settings().knowledge_dir / name)


# ---------------------------------------------------------------- router --
def test_router_uses_first_healthy_provider():
    r = LLMRouter.from_models([("gemini", fake("hello from gemini")), ("groq", fake("x"))])
    ans = run(r.ainvoke([HumanMessage("hi")]))
    assert ans.provider == "gemini" and ans.text == "hello from gemini"


def test_router_falls_back_when_provider_fails():
    r = LLMRouter.from_models([("gemini", failing()), ("groq", fake("from groq"))])
    ans = run(r.ainvoke([HumanMessage("hi")]))
    assert ans.provider == "groq"
    st = {s["provider"]: s for s in r.status()}
    assert st["gemini"]["healthy"] is False and st["gemini"]["failures"] == 1


def test_failed_provider_is_skipped_during_cooldown():
    gemini = failing()
    r = LLMRouter.from_models([("gemini", gemini), ("groq", fake("a", "b"))], cooldown_s=60)
    run(r.ainvoke([HumanMessage("1")]))
    run(r.ainvoke([HumanMessage("2")]))
    assert {s["provider"]: s["failures"] for s in r.status()}["gemini"] == 1  # not retried


def test_router_returns_none_when_all_fail():
    r = LLMRouter.from_models([("gemini", failing()), ("groq", failing())])
    assert run(r.ainvoke([HumanMessage("hi")])) is None


# ------------------------------------------------------------------- RAG --
def test_tokenizer_stems_and_drops_stopwords():
    assert tokenize("How do refunds work for cancelled orders?") == ["refund", "work", "cancel",
                                                                      "order"]


def test_bm25_finds_the_right_document():
    docs = run(kb().retrieve("how long does a card refund take"))
    assert docs and docs[0].metadata["source"] == "returns-and-refunds.md"


def test_rag_answer_uses_llm_and_cites_sources():
    r = LLMRouter.from_models([("groq", fake("Card refunds take 5-7 working days [1]."))])
    ans = run(kb().answer("how long do card refunds take?", r))
    assert ans.found and ans.provider == "groq" and "[1]" in ans.text
    assert ans.sources[0]["source"] == "returns-and-refunds.md"


def test_rag_falls_back_to_excerpt_when_llms_down():
    r = LLMRouter.from_models([("gemini", failing())])
    ans = run(kb().answer("how long do card refunds take?", r))
    assert ans.found and ans.provider is None and "working days" in ans.text


def test_rag_reports_not_found_for_unrelated_question():
    ans = run(kb("clinic").answer("explain quantum chromodynamics", LLMRouter()))
    assert not ans.found


# --------------------------------------------------------------- intents --
def test_rules_handle_actions_and_questions():
    assert match_rules("shop", "please cancel my order") == "cancel_order"
    assert match_rules("shop", "how long does a refund take") == "faq"  # question, not action
    assert match_rules("bank", "there is a transaction I didnt make") == "dispute"
    assert match_rules("clinic", "cancel my appointment") == "my_appointments"
    assert match_rules("clinic", "I need a skin doctor") == "book_appointment"
    assert match_rules("shop", "can I talk to the owner") == "human"


def test_llm_classifies_what_rules_miss():
    r = LLMRouter.from_models([("gemini", fake("block_card"))])
    intent, provider = run(classify("bank", "my wallet got pickpocketed on the bus", r))
    assert intent == "block_card" and provider == "gemini"


def test_unknown_llm_label_becomes_faq():
    r = LLMRouter.from_models([("gemini", fake("launch_rocket"))])
    assert run(classify("bank", "something odd", r))[0] == "faq"
