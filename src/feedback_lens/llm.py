"""Everything related to talking to models through OpenRouter.

📚 COURSE: Sprint 1 · Part 2 "Accessing LLMs through an API"
    OpenRouter speaks the same protocol as the OpenAI API. That is why we can
    use LangChain's `ChatOpenAI` class and only change `base_url` and `api_key`.
📚 COURSE: Sprint 2 · Part 1 "LangChain Models"
    LangChain gives one interface for every provider. Switching from GPT to
    another model is a one-line change of the model slug.
📚 COURSE: Sprint 3 · Part 2 "Setup: connect to OpenRouter"
    The exact pattern from the course: ChatOpenAI + OpenRouter base_url.
"""

from __future__ import annotations

import functools
from dataclasses import dataclass, field

import requests
from langchain_core.messages import AIMessage, BaseMessage
from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from feedback_lens.config import FALLBACK_PRICES_PER_M, settings

# OpenRouter uses these optional headers to show your app name in its dashboard.
_OPENROUTER_HEADERS = {
    "HTTP-Referer": "https://github.com/your-username/ask-your-data",
    "X-Title": "Feedback Lens",
}


class MissingApiKeyError(RuntimeError):
    """Raised when we try to call a model without an OpenRouter key."""


def _require_key() -> str:
    if not settings.has_api_key:
        raise MissingApiKeyError(
            "OPENROUTER_API_KEY is not set. Copy .env.example to .env and paste your key."
        )
    return settings.openrouter_api_key


def get_chat_model(
    model: str | None = None,
    reasoning_effort: str | None = None,
    max_tokens: int | None = None,
) -> ChatOpenAI:
    """Create a chat model that talks to OpenRouter.

    Args:
        model: OpenRouter slug, for example "openai/gpt-5-mini".
        reasoning_effort: minimal / low / medium / high.
        max_tokens: optional cap on the answer length.

    📚 COURSE: Sprint 1 · Part 3 "Understanding LLM settings"
    - We do NOT set temperature: the GPT-5 family is a reasoning model family
      and rejects or ignores sampling parameters. The course explains that for
      reasoning models, reasoning effort matters more than temperature.
    - "OpenRouter portable equivalent": use extra_body={"reasoning": {"effort": ...}}
      instead of the OpenAI-only `reasoning_effort` parameter.
    - max_tokens is a cost/latency safety rail.
    """
    effort = reasoning_effort or settings.reasoning_effort
    return ChatOpenAI(
        model=model or settings.chat_model,
        api_key=_require_key(),
        base_url=settings.openrouter_base_url,
        default_headers=_OPENROUTER_HEADERS,
        extra_body={"reasoning": {"effort": effort}},
        max_tokens=max_tokens,
        timeout=90,  # seconds; reasoning models can be slow
        max_retries=2,  # retry transient network / 5xx errors automatically
    )


def get_embeddings() -> OpenAIEmbeddings:
    """Embedding model used to turn text chunks into vectors for ChromaDB.

    📚 COURSE: Sprint 2 · Part 2 "How do we get these vectors from text? Embedding models"

    Junior-dev gotcha: `check_embedding_ctx_length=False` is REQUIRED for
    non-OpenAI embedding models. With the default (True), LangChain converts
    the text into OpenAI token IDs before sending it, which other providers
    (like Qwen through OpenRouter) do not understand.
    """
    return OpenAIEmbeddings(
        model=settings.embedding_model,
        api_key=_require_key(),
        base_url=settings.openrouter_base_url,
        default_headers=_OPENROUTER_HEADERS,
        check_embedding_ctx_length=False,
    )


# ---------------------------------------------------------------------------
# Cost tracking
# 📚 COURSE: Sprint 1 · Part 6 optional task "Calculate and provide output to
# the user on the price of the prompt. You can retrieve current model pricing
# via the OpenRouter models endpoint."
# ---------------------------------------------------------------------------
@functools.lru_cache(maxsize=1)
def fetch_model_prices() -> dict[str, tuple[float, float]]:
    """Download live prices from OpenRouter (USD per 1M tokens: input, output).

    `lru_cache` remembers the result, so we call the endpoint only once per
    app run. If the request fails (offline, timeout) we fall back to defaults.
    """
    prices = dict(FALLBACK_PRICES_PER_M)
    try:
        resp = requests.get(f"{settings.openrouter_base_url}/models", timeout=5)
        resp.raise_for_status()
        for m in resp.json().get("data", []):
            pricing = m.get("pricing") or {}
            # OpenRouter returns USD per SINGLE token as strings, e.g. "0.00000025"
            prices[m["id"]] = (
                float(pricing.get("prompt", 0)) * 1_000_000,
                float(pricing.get("completion", 0)) * 1_000_000,
            )
    except Exception:  # noqa: BLE001 - pricing is a nice-to-have, never crash for it
        pass
    return prices


@dataclass
class Usage:
    """Running total of tokens and dollars for one chat turn or session."""

    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    calls: int = 0
    by_model: dict[str, int] = field(default_factory=dict)

    def add(self, model: str, input_tokens: int, output_tokens: int) -> None:
        price_in, price_out = fetch_model_prices().get(model, (0.0, 0.0))
        self.input_tokens += input_tokens
        self.output_tokens += output_tokens
        self.cost_usd += input_tokens / 1e6 * price_in + output_tokens / 1e6 * price_out
        self.calls += 1
        self.by_model[model] = self.by_model.get(model, 0) + input_tokens + output_tokens

    def add_messages(self, messages: list[BaseMessage], model: str) -> None:
        """Read `usage_metadata` from every AIMessage and add it up.

        LangChain attaches token counts to each AIMessage it receives from the API.
        """
        for msg in messages:
            if isinstance(msg, AIMessage) and msg.usage_metadata:
                self.add(model, msg.usage_metadata.get("input_tokens", 0),
                         msg.usage_metadata.get("output_tokens", 0))

    def to_dict(self) -> dict:
        return {
            "input_tokens": self.input_tokens,
            "output_tokens": self.output_tokens,
            "cost_usd": round(self.cost_usd, 6),
            "calls": self.calls,
        }
