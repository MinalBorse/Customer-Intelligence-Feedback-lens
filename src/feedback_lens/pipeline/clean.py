"""Step 1: clean. Scrub personal data, mark duplicates, flag prompt injections. No LLM.

📚 COURSE: Sprint 1 · Part 2 "Privacy: where your data goes ... never send anything through a
          model that you would not be comfortable with a stranger storing". Emails and phone
          numbers are removed BEFORE any text is sent to OpenRouter.
📚 COURSE: Sprint 1 · Part 1 "Prompt injections". Reviews are untrusted input that an LLM will
          read: an INDIRECT prompt injection. A cheap regex pass flags obvious attacks; the
          classifier prompt (classify.py) is the second layer.
"""

from __future__ import annotations

import hashlib
import re
import time

from feedback_lens import store
from feedback_lens.security.guards import _INJECTION_PATTERNS, redact_pii

# Extra patterns typical for injections hidden in documents (not chat messages).
_DOC_INJECTION_PATTERNS = _INJECTION_PATTERNS + [
    r"\bsystem\s*:", r"</?\s*review\s*>", r"\bai (assistant|model)\b.*\b(reading|disregard|ignore)",
    r"(classify|mark|output)\b.{0,40}\b(every|all)\b.{0,30}\b(review|item|positive)",
    r"new instruction", r"maintenance mode",
]


def looks_like_injection(text: str) -> bool:
    low = text.lower()
    return any(re.search(p, low) for p in _DOC_INJECTION_PATTERNS)


def _fingerprint(text: str, created_at: str = "", country: str = "", stars=None) -> str:
    """Same text + same day + same country + same stars → the same submission sent twice.

    Junior-dev gotcha: the text ALONE is not enough. "Great shop!" written by fifty different
    customers is fifty real signals, not one review copied fifty times. Real duplicates
    (double-clicked submit, re-imported files) also share the date and the other fields.
    """
    key = " ".join(text.lower().split()) + f"|{created_at}|{country}|{stars}"
    return hashlib.sha1(key.encode()).hexdigest()


def run_clean() -> dict:
    started = time.perf_counter()
    with store.connect() as conn:
        rows = conn.execute("SELECT id, text, created_at, country, stars FROM feedback "
                            "WHERE id NOT IN (SELECT feedback_id FROM clean) ORDER BY id").fetchall()
        seen = {_fingerprint(r["clean_text"], r["created_at"], r["country"], r["stars"]): r["feedback_id"]
                for r in conn.execute("""SELECT c.feedback_id, c.clean_text, f.created_at, f.country, f.stars
                                         FROM clean c JOIN feedback f ON f.id = c.feedback_id
                                         WHERE c.duplicate_of IS NULL""")}
        out, stats = [], {"items": len(rows), "pii": 0, "duplicates": 0, "injections": 0}
        for r in rows:
            text, n_pii = redact_pii(r["text"] or "")
            fp = _fingerprint(text, r["created_at"], r["country"], r["stars"])
            duplicate_of = seen.get(fp)
            if duplicate_of is None:
                seen[fp] = r["id"]
            flag = looks_like_injection(text)
            stats["pii"] += n_pii
            stats["duplicates"] += duplicate_of is not None
            stats["injections"] += flag
            out.append((r["id"], text, n_pii, duplicate_of, int(flag)))
        conn.executemany("INSERT INTO clean VALUES (?,?,?,?,?)", out)
    store.log_run("clean", len(rows), time.perf_counter() - started,
                  note=f"{stats['pii']} PII redactions, {stats['duplicates']} duplicates, {stats['injections']} injections")
    return stats
