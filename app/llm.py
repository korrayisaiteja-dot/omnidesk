"""Free-LLM router: try each provider in order, fall through on any failure.

Gemini -> Groq -> OpenRouter (all have free tiers). A provider that fails
(429 rate limit, timeout, outage) is put on a short cooldown so the next
request goes straight to a healthy one instead of waiting on it again.

If every provider is down or none is configured, ``ainvoke`` returns None and
the caller hands the conversation to a human ("connecting you to the owner").

LangChain's ``Runnable.with_fallbacks`` does the same chaining, but it hides
which provider answered. The UI shows that, so the loop is written out here.
"""
from __future__ import annotations

import asyncio
import logging
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage

from .config import Settings

log = logging.getLogger(__name__)


@dataclass
class LLMAnswer:
    text: str
    provider: str


@dataclass
class _Provider:
    name: str
    model: BaseChatModel
    down_until: float = 0.0
    failures: int = 0
    successes: int = 0
    last_error: str = ""


@dataclass
class LLMRouter:
    providers: list[_Provider] = field(default_factory=list)
    timeout_s: float = 20.0
    cooldown_s: float = 60.0

    @classmethod
    def from_models(
        cls, models: Sequence[tuple[str, BaseChatModel]], timeout_s: float = 20.0,
        cooldown_s: float = 60.0,
    ) -> LLMRouter:
        return cls([_Provider(n, m) for n, m in models], timeout_s, cooldown_s)

    @property
    def configured(self) -> list[str]:
        return [p.name for p in self.providers]

    def status(self) -> list[dict]:
        now = time.monotonic()
        return [
            {
                "provider": p.name,
                "healthy": p.down_until <= now,
                "successes": p.successes,
                "failures": p.failures,
                "last_error": p.last_error,
            }
            for p in self.providers
        ]

    async def ainvoke(self, messages: list[BaseMessage]) -> LLMAnswer | None:
        now = time.monotonic()
        ready = [p for p in self.providers if p.down_until <= now]
        # If everything is cooling down, still try them rather than give up instantly.
        for p in ready or self.providers:
            try:
                msg = await asyncio.wait_for(p.model.ainvoke(messages), self.timeout_s)
                text = msg.content if isinstance(msg.content, str) else _join(msg.content)
                if not text.strip():
                    raise ValueError("empty response")
                p.successes += 1
                return LLMAnswer(text.strip(), p.name)
            except Exception as exc:  # noqa: BLE001 - any provider error means "try the next"
                p.failures += 1
                p.last_error = f"{type(exc).__name__}: {str(exc)[:160]}"
                p.down_until = time.monotonic() + self.cooldown_s
                log.warning("LLM provider %s failed: %s", p.name, p.last_error)
        return None


def _join(parts) -> str:
    out = []
    for part in parts:
        if isinstance(part, str):
            out.append(part)
        elif isinstance(part, dict) and part.get("type") == "text":
            out.append(part.get("text", ""))
    return "".join(out)


def build_router(s: Settings) -> LLMRouter:
    """Create chat models for every provider that has a key."""
    models: list[tuple[str, BaseChatModel]] = []
    if s.google_api_key:
        from langchain_google_genai import ChatGoogleGenerativeAI

        models.append((
            f"gemini:{s.gemini_model}",
            ChatGoogleGenerativeAI(
                model=s.gemini_model, google_api_key=s.google_api_key,
                temperature=0.2, max_retries=0,
            ),
        ))
    if s.groq_api_key:
        from langchain_groq import ChatGroq

        models.append((
            f"groq:{s.groq_model}",
            ChatGroq(model=s.groq_model, api_key=s.groq_api_key, temperature=0.2, max_retries=0),
        ))
    if s.openrouter_api_key:
        from langchain_openai import ChatOpenAI

        models.append((
            f"openrouter:{s.openrouter_model}",
            ChatOpenAI(
                model=s.openrouter_model, api_key=s.openrouter_api_key,
                base_url="https://openrouter.ai/api/v1", temperature=0.2, max_retries=0,
            ),
        ))
    return LLMRouter.from_models(models, s.llm_timeout_s, s.provider_cooldown_s)
