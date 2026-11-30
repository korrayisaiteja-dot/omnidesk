"""Retrieval-augmented answers over each business's help documents.

Pipeline (LangChain):
  markdown docs -> MarkdownHeaderTextSplitter -> RecursiveCharacterTextSplitter
  -> BM25 keyword retriever  (always; no API key or model download needed)
  -> + vector retriever       (Gemini embeddings, when GOOGLE_API_KEY is set)
  -> reciprocal-rank fusion   -> top-k chunks -> prompt -> LLM router

When no LLM answers, the best matching passage is returned as-is and the chat
is handed to a human, so the customer still gets something useful.
"""
from __future__ import annotations

import logging
import re
from dataclasses import dataclass
from pathlib import Path

from langchain_core.callbacks import CallbackManagerForRetrieverRun
from langchain_core.documents import Document
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.retrievers import BaseRetriever
from langchain_text_splitters import MarkdownHeaderTextSplitter, RecursiveCharacterTextSplitter
from pydantic import ConfigDict, PrivateAttr
from rank_bm25 import BM25Okapi

from .llm import LLMRouter

log = logging.getLogger(__name__)

_STOP = set(
    "a an the is are was were be been i me my you your we our us it its of to in on for and or "
    "do does did can could would should will what how when where why which who with at by from "
    "this that these those there please hi hello hey about any have has had get".split()
)


def tokenize(text: str) -> list[str]:
    words = re.findall(r"[a-z0-9]+", text.lower())
    out = []
    for w in words:
        if w in _STOP:
            continue
        # very light stemming so "refunds" matches "refund", "cancelled" matches "cancel"
        for suf in ("ing", "led", "ed", "es", "s"):
            if len(w) > 4 and w.endswith(suf):
                w = w[: -len(suf)]
                break
        out.append(w)
    return out


class BM25DocRetriever(BaseRetriever):
    """Keyword retriever built on rank_bm25, exposed as a LangChain retriever."""

    model_config = ConfigDict(arbitrary_types_allowed=True)
    docs: list[Document]
    k: int = 4
    _bm25: BM25Okapi = PrivateAttr()

    def model_post_init(self, __context) -> None:
        self._bm25 = BM25Okapi([tokenize(d.page_content) for d in self.docs])

    def scored(self, query: str) -> list[tuple[Document, float]]:
        toks = tokenize(query)
        if not toks:
            return []
        scores = self._bm25.get_scores(toks)
        ranked = sorted(zip(self.docs, scores, strict=True), key=lambda x: -x[1])
        return [(d, float(s)) for d, s in ranked[: self.k] if s > 0]

    def _get_relevant_documents(
        self, query: str, *, run_manager: CallbackManagerForRetrieverRun
    ) -> list[Document]:
        return [d for d, _ in self.scored(query)]


def rrf(rankings: list[list[Document]], k: int, c: int = 60) -> list[Document]:
    """Reciprocal rank fusion: merge several ranked lists without tuning weights."""
    scores: dict[str, float] = {}
    by_id: dict[str, Document] = {}
    for ranking in rankings:
        for rank, d in enumerate(ranking):
            key = d.metadata.get("id", d.page_content[:80])
            by_id[key] = d
            scores[key] = scores.get(key, 0.0) + 1.0 / (c + rank + 1)
    return [by_id[i] for i in sorted(scores, key=lambda i: -scores[i])[:k]]


def load_documents(folder: Path) -> list[Document]:
    headers = [("#", "title"), ("##", "section")]
    md_split = MarkdownHeaderTextSplitter(headers_to_split_on=headers, strip_headers=False)
    char_split = RecursiveCharacterTextSplitter(chunk_size=700, chunk_overlap=80)
    chunks: list[Document] = []
    for path in sorted(folder.glob("*.md")):
        for section in md_split.split_text(path.read_text(encoding="utf-8")):
            for piece in char_split.split_documents([section]):
                piece.metadata["source"] = path.name
                piece.metadata["id"] = f"{path.stem}-{len(chunks)}"
                chunks.append(piece)
    return chunks


PROMPT = ChatPromptTemplate.from_messages([
    ("system",
     "You are the customer-support assistant for {business_name}. Answer the customer's "
     "question using ONLY the help-centre excerpts below. Be friendly and brief (2-5 "
     "sentences). Cite the excerpts you used like [1] or [2]. If the answer is not in the "
     "excerpts, say you are not sure and offer to connect them to a human agent. Never invent "
     "order numbers, amounts, dates or policies.\n\nHelp-centre excerpts:\n{context}"),
    MessagesPlaceholder("history"),
    ("human", "{question}"),
])


@dataclass
class RagAnswer:
    text: str
    provider: str | None
    sources: list[dict]
    found: bool


class KnowledgeBase:
    def __init__(self, business_name: str, folder: Path, k: int = 4) -> None:
        self.business_name = business_name
        self.docs = load_documents(folder)
        self.k = k
        self.bm25 = BM25DocRetriever(docs=self.docs, k=k)
        self.vector = None  # set by enable_embeddings()

    def enable_embeddings(self, api_key: str) -> None:
        """Add a vector retriever (Gemini embeddings). Failure just keeps BM25-only."""
        try:
            from langchain_core.vectorstores import InMemoryVectorStore
            from langchain_google_genai import GoogleGenerativeAIEmbeddings

            emb = GoogleGenerativeAIEmbeddings(model="models/gemini-embedding-001",
                                               google_api_key=api_key)
            store = InMemoryVectorStore.from_documents(self.docs, emb)
            self.vector = store.as_retriever(search_kwargs={"k": self.k})
            log.info("%s: hybrid retrieval enabled (%d chunks)", self.business_name, len(self.docs))
        except Exception as exc:  # noqa: BLE001
            log.warning("%s: embeddings unavailable, BM25 only: %s", self.business_name, exc)

    async def retrieve(self, query: str) -> list[Document]:
        keyword = [d for d, _ in self.bm25.scored(query)]
        if self.vector is None:
            return keyword
        try:
            semantic = await self.vector.ainvoke(query)
        except Exception as exc:  # noqa: BLE001
            log.warning("vector search failed, using BM25 only: %s", exc)
            return keyword
        if not keyword:
            return semantic[: self.k]
        return rrf([keyword, semantic], self.k)

    async def answer(
        self, question: str, router: LLMRouter, history: list[tuple[str, str]] | None = None
    ) -> RagAnswer:
        docs = await self.retrieve(question)
        if not docs:
            return RagAnswer("", None, [], found=False)
        sources = [
            {"n": i + 1, "source": d.metadata.get("source"),
             "section": d.metadata.get("section") or d.metadata.get("title"),
             "snippet": d.page_content[:240]}
            for i, d in enumerate(docs)
        ]
        context = "\n\n".join(f"[{i + 1}] {d.page_content}" for i, d in enumerate(docs))
        hist: list[BaseMessage] = []
        for role, text in (history or [])[-6:]:
            hist.append(HumanMessage(text) if role == "user" else AIMessage(text))
        messages = PROMPT.format_messages(
            business_name=self.business_name, context=context, history=hist, question=question
        )
        result = await router.ainvoke(messages)
        if result is None:
            return RagAnswer(_extract(docs[0].page_content), None, sources[:1], found=True)
        return RagAnswer(result.text, result.provider, sources, found=True)


def _extract(passage: str, limit: int = 420) -> str:
    """Plain excerpt used when no LLM is reachable."""
    text = re.sub(r"^#+\s*", "", passage, flags=re.M).strip()
    return text if len(text) <= limit else text[:limit].rsplit(" ", 1)[0] + "…"
