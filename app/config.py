"""Settings, all read from environment variables (Hugging Face "secrets" land here)."""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def _load_dotenv(path: Path = ROOT / ".env") -> None:
    """Minimal .env loader for local runs. Real env vars (hosting secrets) win."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split(" #", 1)[0].strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, _, value = line.partition("=")
        os.environ.setdefault(key.strip(), value.strip().strip('"').strip("'"))


_load_dotenv()


def _env(name: str, default: str = "") -> str:
    return os.getenv(name, default).strip()


@dataclass(frozen=True)
class Settings:
    # Free LLM providers, tried in this order. Leave a key empty to skip that provider.
    google_api_key: str = field(default_factory=lambda: _env("GOOGLE_API_KEY"))
    gemini_model: str = field(default_factory=lambda: _env("GEMINI_MODEL", "gemini-2.5-flash"))
    groq_api_key: str = field(default_factory=lambda: _env("GROQ_API_KEY"))
    groq_model: str = field(default_factory=lambda: _env("GROQ_MODEL", "llama-3.3-70b-versatile"))
    openrouter_api_key: str = field(default_factory=lambda: _env("OPENROUTER_API_KEY"))
    openrouter_model: str = field(
        default_factory=lambda: _env("OPENROUTER_MODEL", "meta-llama/llama-3.3-70b-instruct:free")
    )
    llm_timeout_s: float = field(default_factory=lambda: float(_env("LLM_TIMEOUT_S", "20")))
    # After a provider fails (rate limit, outage) skip it for this long.
    provider_cooldown_s: float = field(
        default_factory=lambda: float(_env("PROVIDER_COOLDOWN_S", "60"))
    )
    # Use Gemini embeddings for hybrid (BM25 + vector) retrieval when a Google key is set.
    use_embeddings: bool = field(default_factory=lambda: _env("USE_EMBEDDINGS", "1") == "1")
    # Where the business APIs live. "internal" = the mock APIs mounted inside this app.
    business_api_base: str = field(default_factory=lambda: _env("BUSINESS_API_BASE", "internal"))
    knowledge_dir: Path = field(default_factory=lambda: Path(_env("KNOWLEDGE_DIR", str(ROOT / "knowledge"))))
    session_ttl_s: int = field(default_factory=lambda: int(_env("SESSION_TTL_S", "3600")))
