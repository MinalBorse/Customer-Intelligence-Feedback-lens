"""Tools of the Q&A agent. Unlike project 1, the agent gets NO free-form SQL tool.

Design choice: for a question-answering product over a fixed schema, a few well-typed tools
(Literal parameters, parameterised SQL inside) are safer and easier for the model to use
correctly than letting it write SQL. 📚 COURSE: Sprint 2 · Part 4 "Best practices: keep tools focused".

`search_feedback` also records every item it returned in the agent state (`retrieved`).
The citation checker uses that record: the agent may only cite what it actually saw.
📚 COURSE: Sprint 3 · Part 2 ToolRuntime + Command (tools writing to state).
"""

from __future__ import annotations

import json
from typing import Literal

import pandas as pd
from langchain.tools import ToolRuntime, tool
from langchain_core.messages import ToolMessage
from langgraph.types import Command

from feedback_lens import store
from feedback_lens.search import Filters, filtered_items, search

Country = Literal["DE", "AT", "CH", "NL", "FR", "PL"]
Topic = Literal["delivery", "payment_checkout", "price", "product_quality", "customer_service",
                "app_website", "returns_refunds", "other"]
Sentiment = Literal["positive", "neutral", "negative"]


def _line(r) -> str:
    topics = ", ".join(json.loads(r["topics"])) if r["topics"] else "-"
    text = r["text"] if len(r["text"]) <= 260 else r["text"][:257] + "..."
    return f"[#{r['id']}] {r['created_at']} {r['country']} {'★' * int(r['stars'] or 0)} {r['sentiment']} ({topics}): {text}"


@tool
def search_feedback(query: str, runtime: ToolRuntime, country: Country | None = None, topic: Topic | None = None,
                    sentiment: Sentiment | None = None, date_from: str | None = None, date_to: str | None = None,
                    k: int = 8) -> Command:
    """Find individual customer feedback items, to read what customers actually wrote and to cite them.
    Filter first (country, topic, sentiment, dates), then the query ranks by relevance.

    Args:
        query: what to look for, e.g. 'payment button not working in app'.
        country: DE, AT, CH, NL, FR or PL.
        topic: one of the fixed topics.
        sentiment: positive, neutral or negative.
        date_from: inclusive start date YYYY-MM-DD.
        date_to: inclusive end date YYYY-MM-DD.
        k: number of items to return (max 12).
    """
    df = search(query, Filters(country, topic, sentiment, None, None, date_from, date_to), k=min(k, 12))
    text = "No feedback matches these filters." if df.empty else "\n".join(_line(r) for _, r in df.iterrows())
    retrieved = {int(r["id"]): r["text"] for _, r in df.iterrows()}
    return Command(update={"messages": [ToolMessage(text, tool_call_id=runtime.tool_call_id)],
                           "retrieved": retrieved})


@tool
def feedback_stats(group_by: Literal["topic", "country", "sentiment", "month", "source", "language", "theme"],
                   country: Country | None = None, topic: Topic | None = None, sentiment: Sentiment | None = None,
                   date_from: str | None = None, date_to: str | None = None) -> str:
    """Count feedback and summarise sentiment, grouped by one dimension. Use it for every number you report.

    Args:
        group_by: topic, country, sentiment, month, source, language or theme.
        country, topic, sentiment, date_from, date_to: optional filters (dates YYYY-MM-DD).
    """
    df = filtered_items(Filters(country, topic, sentiment, None, None, date_from, date_to))
    if df.empty:
        return "No feedback matches these filters."
    if group_by == "topic":
        df = df.assign(topic=df["topics"].map(json.loads)).explode("topic")
    if group_by == "month":
        df["month"] = df["created_at"].str[:7]
    out = df.groupby(group_by).agg(items=("id", "count"),
                                   negative_pct=("sentiment", lambda s: round(100 * (s == "negative").mean(), 1)),
                                   avg_stars=("stars", lambda s: round(s.mean(), 2)))
    return f"{len(df)} items match.\n" + out.sort_values("items", ascending=False).head(25).to_markdown()


@tool
def topic_trend(topic: Topic, country: Country | None = None, date_from: str | None = None,
                date_to: str | None = None) -> str:
    """Weekly number of feedback items and negative items for one topic. Use it to see when a problem
    started and ended.

    Args:
        topic: one of the fixed topics.
        country: optional country filter.
        date_from: optional start YYYY-MM-DD.
        date_to: optional end YYYY-MM-DD.
    """
    df = filtered_items(Filters(country, topic, None, None, None, date_from, date_to))
    if df.empty:
        return "No feedback matches these filters."
    dates = pd.to_datetime(df["created_at"])
    df["week"] = (dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.strftime("%Y-%m-%d")
    out = df.groupby("week").agg(items=("id", "count"), negative=("sentiment", lambda s: int((s == "negative").sum())))
    return out.tail(26).to_markdown()


@tool
def list_themes() -> str:
    """The themes discovered automatically by clustering all feedback, with size and share of negative items."""
    with store.connect(readonly=True) as conn:
        rows = conn.execute("SELECT label, description, size, negative_share, keywords FROM themes "
                            "ORDER BY size DESC").fetchall()
    if not rows:
        return "No themes yet: run the pipeline."
    return "\n".join(f"- {r['label']} ({r['size']} items, {100 * r['negative_share']:.0f}% negative): "
                     f"{r['description']} Keywords: {', '.join(json.loads(r['keywords']))}" for r in rows)


@tool
def list_alerts() -> str:
    """Weeks in which negative feedback about a topic spiked far above normal, with the main country."""
    with store.connect(readonly=True) as conn:
        rows = conn.execute("SELECT * FROM alerts ORDER BY robust_z DESC").fetchall()
    if not rows:
        return "No alerts."
    return "\n".join(f"- week of {r['week']}: {r['topic']} {r['negative_count']} negative items "
                     f"(normal ≈ {r['expected']:.0f}, z={r['robust_z']}); {100 * r['top_country_share']:.0f}% "
                     f"from {r['top_country']}" for r in rows)


ASK_TOOLS = [search_feedback, feedback_stats, topic_trend, list_themes, list_alerts]
