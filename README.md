# OmniDesk: RAG support agent that calls business APIs

[![CI](https://github.com/korrayisaiteja-dot/omnidesk/actions/workflows/ci.yml/badge.svg)](https://github.com/korrayisaiteja-dot/omnidesk/actions/workflows/ci.yml)

A customer-support chatbot for three kinds of business (**e-commerce, bank, clinic**) built with **LangChain** and **FastAPI**.

- When a customer asks to *do* something (cancel an order, block a card, book a doctor), the bot detects the intent, calls the business's REST API, and replies with **interactive pickers**: list pickers, time-slot pickers, quick replies, confirm buttons and result cards.
- When a customer asks a *question* ("what's the return window for phones?"), it answers with **RAG** over the business's help-centre documents and cites its sources.
- It runs on **free LLM APIs** (Gemini, then Groq, then OpenRouter), switching to the next provider whenever one is rate-limited or down. If all of them are unavailable, it tells the customer it is **connecting them to the owner** and opens a handoff ticket.

> **Live demo:** _add your Hugging Face Space link here_

## How a message flows

```
customer message ──► intent detection ─┬─► action intent ──► business REST API ──► reply + pickers
   (or picker tap)    rules first,     │   (cancel_order,    GET /api/shop/orders   list / time picker,
                      LLM if unsure    │    block_card, …)   POST …/cancel          confirm, card
                                       │
                                       ├─► FAQ ──► hybrid retrieval ──► LLM router ──► answer + [1][2] sources
                                       │          BM25 + Gemini embeddings  Gemini → Groq → OpenRouter
                                       │                                     │ all down?
                                       │                                     ▼
                                       └─► "human" ──────────────────► handoff ticket ("connecting you to the owner")
```

## Design choices

| Decision | Why |
|---|---|
| **Actions never depend on the LLM.** Cancels, card blocks and bookings use fixed flows that call the API. | A language model should not be the thing that decides to cancel someone's order. These flows are predictable, testable, and keep working when every free LLM is rate-limited. |
| **Rules first, LLM second for intents.** Keyword rules catch the common phrasings for free; only unclear messages are sent to the LLM. | Saves free-tier quota and cuts latency. Policy questions ("how long do refunds take?") are recognised as FAQs, not actions. |
| **Provider router with cooldown.** A provider that fails (429, timeout) is skipped for 60 s. | The next request doesn't wait on a provider that is known to be down. The UI shows which model answered. |
| **Hybrid retrieval.** BM25 always, plus Gemini embeddings when a key is set, merged with reciprocal-rank fusion. | BM25 works with no key and no model download. Embeddings add semantic matches. RRF merges both rankings without tuning weights. |
| **Graceful degradation.** No LLM available → the bot shares the best help-article excerpt and opens a ticket. | The customer always gets something useful, and a human is told. |
| **Business APIs over HTTP.** The bot calls `/api/...` through an `httpx` client, never the database directly. | Point `BUSINESS_API_BASE` at real systems and no bot code changes. Every call is shown in the UI. |
| **Channel-neutral widgets in their own UI module.** Replies are JSON (`list_picker`, `time_picker`, …), rendered by `static/pickers/pickers.js`, which knows nothing about the chat app. | The pickers can be reused on another page or swapped for a WhatsApp or Apple Messages adapter without touching the chat client. See them all at `/pickers`. |

## What each business can do

| Business | Actions (call the API, reply with pickers) | Knowledge base (RAG) |
|---|---|---|
| **NovaMart** (shop) | track order · cancel (only before shipping) · return/refund with reason picker · pick a 2-hour delivery slot | returns & refunds, shipping, payments, warranty |
| **Kaveri Bank** | block card (confirm step) · recent transactions · dispute a charge · book a branch visit (branch → purpose → time) | card limits, fraud liability, dispute timelines, branch hours |
| **CareWell Clinic** | find a doctor by specialty and book a slot · view / cancel / reschedule appointments | timings, fees, fasting for tests, insurance |
| All three | "talk to a human" → handoff ticket, shown in the **Owner inbox** | |

## Run it locally

```bash
pip install -r requirements-dev.txt
cp .env.example .env        # add at least one free key (optional; it runs without keys too)
uvicorn app.main:app --reload --port 7860
# open http://localhost:7860
pytest -q                   # 27 tests, run offline with fake LLMs
```

On Windows, double-click `run_windows.bat`.

Free keys: [Gemini](https://aistudio.google.com/apikey) · [Groq](https://console.groq.com/keys) · [OpenRouter](https://openrouter.ai/keys)

## Deploy for free (Render)

[![Deploy to Render](https://render.com/images/deploy-to-render-button.svg)](https://render.com/deploy?repo=https://github.com/korrayisaiteja-dot/omnidesk)

1. Click the button and sign in to Render with GitHub.
2. Render reads `render.yaml`, builds the Dockerfile, and runs it on the **free** plan.
3. When asked, paste a free `GOOGLE_API_KEY` and/or `GROQ_API_KEY`. They are stored as secrets, never in the code.
4. Every push to `main` redeploys automatically.

Free services sleep after 15 minutes without traffic, so the first visit after a break takes about a minute to wake up. The same Dockerfile also runs on Koyeb, Cloud Run or any Docker host (it reads `$PORT`).

## Project layout

```
app/
  main.py            FastAPI app: /chat, /status, UI, mounts the business APIs
  engine.py          conversation flows: intent → API calls → pickers
  intents.py         rule-based + LLM intent classification
  rag.py             LangChain splitters, BM25 retriever, embeddings, RRF, grounded prompt
  llm.py             free-provider router with fallback and cooldown
  schemas.py         reply + widget models (list/time picker, quick replies, confirm, card)
  businesses/
    api.py           mock REST APIs for shop, bank, clinic, handoff
    store.py         in-memory demo data (regenerated relative to today)
    client.py        httpx client the bot uses to call the APIs
  static/
    pickers/         standalone picker UI module (pickers.js + pickers.css), no app dependencies
    js/client.js     chat client: calls /chat, renders replies, uses the pickers module
    css/app.css      chat layout and theme
    index.html       chat page: "under the hood" panel, owner inbox
    pickers.html     picker gallery at /pickers: every widget on its own with its JSON
knowledge/{shop,bank,clinic}/*.md   help-centre documents used for RAG
tests/                              27 tests: router fallback, RAG, intents, every flow
```

## Limitations and next steps

- The demo data lives in memory and resets on restart. A real deployment would use Postgres.
- Sessions are in memory, so one instance only. Next step: Redis for sessions, so it can scale out.
- Customer identity is a fixed demo user. A real channel would pass an authenticated customer ID.
- Next: stream LLM tokens, add a WhatsApp adapter for the widgets, and build an evaluation set for retrieval quality.

## License

MIT
