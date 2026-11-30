import sys
from pathlib import Path

import pytest
from langchain_core.language_models.fake_chat_models import GenericFakeChatModel
from langchain_core.messages import AIMessage

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from app.businesses.store import reset_store  # noqa: E402


class FailingModel(GenericFakeChatModel):
    """Behaves like a provider that is rate-limited or down."""

    async def _agenerate(self, *args, **kwargs):
        raise RuntimeError("429 RESOURCE_EXHAUSTED")


def fake(*replies: str) -> GenericFakeChatModel:
    return GenericFakeChatModel(messages=iter([AIMessage(r) for r in replies]))


def failing() -> FailingModel:
    return FailingModel(messages=iter([]))


@pytest.fixture(autouse=True)
def fresh_store():
    reset_store()
    yield
