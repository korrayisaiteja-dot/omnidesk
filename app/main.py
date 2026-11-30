"""FastAPI entry point: chat API, business APIs, web UI."""
from __future__ import annotations

import asyncio
import logging
import time
from contextlib import asynccontextmanager
from pathlib import Path

import httpx
from fastapi import FastAPI
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from .businesses.api import router as business_router
from .businesses.client import BusinessClient
from .businesses.store import DEMO_CUSTOMER
from .config import Settings
from .engine import NAMES, Engine, Session
from .llm import LLMRouter, build_router
from .rag import KnowledgeBase
from .schemas import ChatRequest, Reply

logging.basicConfig(level=logging.INFO, format="%(levelname)s %(name)s: %(message)s")
STATIC = Path(__file__).parent / "static"


def create_app(settings: Settings | None = None, router: LLMRouter | None = None) -> FastAPI:
    settings = settings or Settings()
    llm = router if router is not None else build_router(settings)
    kbs = {b: KnowledgeBase(NAMES[b], settings.knowledge_dir / b) for b in NAMES}
    sessions: dict[str, Session] = {}
    state: dict = {"retrieval": "bm25"}

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if settings.business_api_base == "internal":
            http = httpx.AsyncClient(transport=httpx.ASGITransport(app=app),
                                     base_url="http://internal", timeout=10)
        else:
            http = httpx.AsyncClient(base_url=settings.business_api_base, timeout=10)
        app.state.engine = Engine(llm, kbs, BusinessClient(http))
        if settings.google_api_key and settings.use_embeddings:
            # Embedding the docs makes network calls; do it in the background so the
            # app starts instantly and BM25 serves requests in the meantime.
            async def embed():
                for kb in kbs.values():
                    await asyncio.to_thread(kb.enable_embeddings, settings.google_api_key)
                if all(kb.vector is not None for kb in kbs.values()):
                    state["retrieval"] = "hybrid (BM25 + Gemini embeddings)"
            app.state.embed_task = asyncio.create_task(embed())
        yield
        await http.aclose()

    app = FastAPI(title="OmniDesk", version="1.0.0", lifespan=lifespan,
                  description="RAG support chatbot that calls business APIs.")
    app.include_router(business_router)
    app.mount("/static", StaticFiles(directory=STATIC), name="static")

    def get_session(req: ChatRequest) -> Session:
        now = time.monotonic()
        # Drop idle sessions so memory stays bounded.
        if len(sessions) > 5000:
            for k in [k for k, s in sessions.items() if now - s.last_seen > settings.session_ttl_s]:
                sessions.pop(k, None)
        key = f"{req.business}:{req.session_id}"
        s = sessions.get(key)
        if s is None:
            s = sessions[key] = Session(business=req.business,
                                        customer=DEMO_CUSTOMER[req.business])
        s.last_seen = now
        return s

    @app.post("/chat", response_model=Reply)
    async def chat(req: ChatRequest) -> Reply:
        engine: Engine = app.state.engine
        session = get_session(req)
        if req.action:
            session.history.append(("user", req.action.label or req.action.value))
            return await engine.handle(session, None, (req.action.name, req.action.value))
        if not (req.message or "").strip():
            return engine.greeting(req.business)
        session.history.append(("user", req.message.strip()))
        return await engine.handle(session, req.message, None)

    @app.get("/status")
    async def status() -> dict:
        return {
            "llm_providers": llm.status(),
            "llm_order": llm.configured,
            "retrieval": state["retrieval"],
            "knowledge_chunks": {b: len(kb.docs) for b, kb in kbs.items()},
            "business_api": settings.business_api_base,
        }

    @app.get("/healthz")
    async def healthz() -> dict:
        return {"status": "ok"}

    @app.get("/", include_in_schema=False)
    async def index() -> FileResponse:
        return FileResponse(STATIC / "index.html")

    @app.get("/pickers", include_in_schema=False)
    async def pickers() -> FileResponse:
        return FileResponse(STATIC / "pickers.html")

    return app


app = create_app()
