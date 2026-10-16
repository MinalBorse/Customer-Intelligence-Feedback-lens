"""Search feedback: SQL filters first, then hybrid ranking (BM25 + vectors, fused with RRF).

📚 COURSE: Sprint 2 · Part 2 "Hybrid search ... keyword search ensures exact matches aren't missed,
          while vector search captures semantic relationships".
New compared with project 1: METADATA FILTERING. "What do Polish customers say about delivery in
January?" is first narrowed with SQL (country=PL, topic=delivery, dates) and only then ranked by
meaning. Filtering before ranking is how production RAG systems keep answers on-scope.

Suspicious items (possible prompt injections) and duplicates are excluded by default, so the
agent never reads an attacker's instructions.
"""

from __future__ import annotations

import re
from dataclasses import dataclass

import numpy as np
import pandas as pd
from rank_bm25 import BM25Okapi

from feedback_lens import store
from feedback_lens.config import settings

RRF_K = 60


@dataclass
class Filters:
    country: str | None = None
    topic: str | None = None
    sentiment: str | None = None
    source: str | None = None
    language: str | None = None
    date_from: str | None = None
    date_to: str | None = None
    include_suspicious: bool = False


def filtered_items(f: Filters) -> pd.DataFrame:
    """All labelled, non-duplicate items matching the filters. Parameterised SQL: no injection."""
    where, params = ["c.duplicate_of IS NULL"], []
    if not f.include_suspicious:
        where.append("c.injection_flag = 0 AND COALESCE(l.suspicious, 0) = 0")
    for col, value in [("f.country", f.country), ("l.sentiment", f.sentiment), ("f.source", f.source),
                       ("l.language", f.language)]:
        if value:
            where.append(f"{col} = ?")
            params.append(value)
    if f.topic:
        where.append("l.topics LIKE ?")
        params.append(f'%"{f.topic}"%')
    if f.date_from:
        where.append("f.created_at >= ?")
        params.append(f.date_from)
    if f.date_to:
        where.append("f.created_at <= ?")
        params.append(f.date_to)
    sql = f"""SELECT f.id, f.created_at, f.country, f.source, f.stars, c.clean_text AS text,
                     l.sentiment, l.sentiment_score, l.topics, l.summary_en, l.language, l.urgency,
                     t.label AS theme
              FROM feedback f JOIN clean c ON c.feedback_id = f.id
              JOIN labels l ON l.feedback_id = f.id
              LEFT JOIN assignments a ON a.feedback_id = f.id LEFT JOIN themes t ON t.theme_id = a.theme_id
              WHERE {' AND '.join(where)} ORDER BY f.created_at"""
    with store.connect(readonly=True) as conn:
        return pd.read_sql(sql, conn, params=params)


def _tokens(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


def _vector_ranking(query: str, ids: np.ndarray) -> list[int]:
    """Rank candidate ids by cosine similarity to the query (only with API embeddings)."""
    if not (settings.has_api_key and settings.embeddings_path.exists()):
        return []
    data = np.load(settings.embeddings_path)
    if str(data["method"]) != "api":
        return []  # TF-IDF vectors can't embed a new query without the fitted vectoriser
    try:
        from langchain_openai import OpenAIEmbeddings
        q = np.array(OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openrouter_api_key,
                                      base_url=settings.openrouter_base_url,
                                      check_embedding_ctx_length=False).embed_query(query), dtype=np.float32)
    except Exception:  # noqa: BLE001 - graceful degradation: keyword search still works
        return []
    index = {int(i): n for n, i in enumerate(data["ids"])}
    rows = [index[i] for i in ids if i in index]
    sims = data["vectors"][rows] @ (q / (np.linalg.norm(q) + 1e-9))
    order = np.argsort(sims)[::-1]
    return [int(data["ids"][rows[j]]) for j in order[:50]]


def search(query: str, filters: Filters | None = None, k: int = 8) -> pd.DataFrame:
    df = filtered_items(filters or Filters())
    if df.empty:
        return df
    docs = (df["text"].fillna("") + " " + df["summary_en"].fillna("")).tolist()
    scores = BM25Okapi([_tokens(d) for d in docs]).get_scores(_tokens(query))
    bm25 = [int(df["id"].iloc[i]) for i in np.argsort(scores)[::-1][:50] if scores[i] > 0]
    vec = _vector_ranking(query, df["id"].to_numpy())
    fused: dict[int, float] = {}
    for ranking in (bm25, vec):
        for rank, fid in enumerate(ranking, start=1):
            fused[fid] = fused.get(fid, 0) + 1 / (RRF_K + rank)
    if not fused:  # nothing matched the words: return the most recent items in the filter
        return df.tail(k)
    top = sorted(fused, key=fused.get, reverse=True)[:k]
    return df.set_index("id").loc[top].reset_index()
