"""Step 3: embed. Turn every item into a vector so similar feedback lands close together.

Trick: we embed the ENGLISH SUMMARY from step 2, not the original text. A German and a Polish
complaint about the same broken Pay button then get almost the same vector, so they end up in
the same theme. Multilingual data becomes one space.

📚 COURSE: Sprint 2 · Part 2 "Embedding models ... text is converted into vectors that capture meaning"
Fallback without an API key: TF-IDF on character n-grams + SVD (a classic "LSA" embedding).
Lower quality, but the pipeline, tests and demo still work offline.
"""

from __future__ import annotations

import time

import numpy as np

from feedback_lens import store
from feedback_lens.config import settings


def _texts() -> tuple[list[int], list[str]]:
    with store.connect() as conn:
        rows = conn.execute("""SELECT c.feedback_id AS id, COALESCE(l.summary_en, c.clean_text) AS text
                               FROM clean c LEFT JOIN labels l ON l.feedback_id = c.feedback_id
                               WHERE c.duplicate_of IS NULL ORDER BY c.feedback_id""").fetchall()
    return [r["id"] for r in rows], [r["text"] for r in rows]


def tfidf_vectors(texts: list[str], dims: int = 128) -> np.ndarray:
    from sklearn.decomposition import TruncatedSVD
    from sklearn.feature_extraction.text import TfidfVectorizer
    matrix = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), min_df=2, sublinear_tf=True).fit_transform(texts)
    dims = min(dims, matrix.shape[1] - 1)
    return TruncatedSVD(n_components=dims, random_state=0).fit_transform(matrix).astype(np.float32)


def api_vectors(texts: list[str]) -> np.ndarray:
    from langchain_openai import OpenAIEmbeddings
    emb = OpenAIEmbeddings(model=settings.embedding_model, api_key=settings.openrouter_api_key,
                           base_url=settings.openrouter_base_url, check_embedding_ctx_length=False, chunk_size=128)
    return np.array(emb.embed_documents(texts), dtype=np.float32)


def run_embed(method: str | None = None) -> dict:
    """method: 'api' (OpenRouter embeddings) or 'tfidf'. Default: api if a key is set."""
    started = time.perf_counter()
    method = method or ("api" if settings.has_api_key else "tfidf")
    ids, texts = _texts()
    vectors = api_vectors(texts) if method == "api" else tfidf_vectors(texts)
    vectors /= np.linalg.norm(vectors, axis=1, keepdims=True) + 1e-9   # unit length → dot product = cosine
    np.savez_compressed(settings.embeddings_path, ids=np.array(ids), vectors=vectors, method=method)
    store.log_run("embed", len(ids), time.perf_counter() - started,
                  model=settings.embedding_model if method == "api" else "tfidf-lsa")
    return {"items": len(ids), "method": method, "dims": int(vectors.shape[1])}


def load_vectors() -> tuple[np.ndarray, np.ndarray, str]:
    data = np.load(settings.embeddings_path)
    return data["ids"], data["vectors"], str(data["method"])
