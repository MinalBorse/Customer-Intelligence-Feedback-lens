"""Central configuration, read once from `.env`.

📚 COURSE: Sprint 1 · Part 2: API key in `.env`, loaded with python-dotenv, never committed.
📚 COURSE: Sprint 3 · Part 5 "Choosing language models": the BULK classification uses the
          cheapest model (thousands of short texts), the agent and theme naming use a stronger one.
"""

from __future__ import annotations

import os
from pathlib import Path

from dotenv import load_dotenv
from pydantic import BaseModel, Field

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

AVAILABLE_CHAT_MODELS = {
    "openai/gpt-5-nano": "GPT-5 nano (cheapest: good for bulk classification)",
    "openai/gpt-5-mini": "GPT-5 mini (recommended for the agent)",
    "openai/gpt-5": "GPT-5 (most capable)",
}
REASONING_EFFORTS = ["minimal", "low", "medium", "high"]
FALLBACK_PRICES_PER_M = {
    "openai/gpt-5-mini": (0.25, 2.00), "openai/gpt-5-nano": (0.05, 0.40),
    "openai/gpt-5": (1.25, 10.00), "qwen/qwen3-embedding-8b": (0.01, 0.0),
}


def _env(name: str, default: str) -> str:
    return os.getenv(name, default)


class Settings(BaseModel):
    openrouter_api_key: str = Field(default_factory=lambda: _env("OPENROUTER_API_KEY", ""))
    openrouter_base_url: str = "https://openrouter.ai/api/v1"

    classify_model: str = Field(default_factory=lambda: _env("CLASSIFY_MODEL", "openai/gpt-5-nano"))
    chat_model: str = Field(default_factory=lambda: _env("AGENT_MODEL", "openai/gpt-5-mini"))
    theme_model: str = Field(default_factory=lambda: _env("THEME_MODEL", "openai/gpt-5-mini"))
    judge_model: str = Field(default_factory=lambda: _env("JUDGE_MODEL", "openai/gpt-5"))
    embedding_model: str = Field(default_factory=lambda: _env("EMBEDDING_MODEL", "qwen/qwen3-embedding-8b"))
    reasoning_effort: str = Field(default_factory=lambda: _env("REASONING_EFFORT", "low"))

    # Batching: 20 reviews per LLM call, 6 calls at the same time.
    batch_size: int = Field(default_factory=lambda: int(_env("BATCH_SIZE", "20")))
    max_concurrency: int = Field(default_factory=lambda: int(_env("MAX_CONCURRENCY", "6")))
    max_agent_tool_calls: int = 10
    max_model_calls: int = 12
    max_input_chars: int = 2000
    max_sql_rows: int = 200
    sql_timeout_seconds: float = 5.0

    data_dir: Path = PROJECT_ROOT / "data"

    @property
    def db_path(self) -> Path:
        return self.data_dir / "feedback.db"

    @property
    def embeddings_path(self) -> Path:
        return self.data_dir / "embeddings.npz"

    @property
    def threads_db_path(self) -> Path:
        return self.data_dir / "threads.db"

    @property
    def database_path(self) -> Path:  # name used by modules shared with project 1
        return self.db_path

    @property
    def has_api_key(self) -> bool:
        return bool(self.openrouter_api_key.strip())


settings = Settings()
settings.data_dir.mkdir(parents=True, exist_ok=True)
