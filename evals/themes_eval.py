"""Do the discovered themes match the real ones? Works offline (TF-IDF) or with API embeddings.

Metrics against the hidden ground-truth theme of each item:
    ARI / NMI   agreement between clusters and true themes (1 = identical, 0 = random)
    purity      share of items that belong to their cluster's majority true theme
    incident concentration  for each planted incident: share of its items that landed in ONE cluster.
                This is what matters for the business: did the app payment bug show up as a theme?

Comparing a TF-IDF run with an API-embedding run is a good interview story: embedding the
English summaries merges four languages into one space (see pipeline/embed.py).

Run:  uv run python -m evals.themes_eval
"""

from __future__ import annotations

import pandas as pd
from sklearn.metrics import adjusted_rand_score, normalized_mutual_info_score

from evals.common import save_report
from feedback_lens import store

INCIDENTS = ["app_payment_bug", "courier_strike", "electronics_price"]


def main() -> None:
    with store.connect() as conn:
        df = pd.read_sql("""SELECT a.theme_id, t.theme AS truth, th.label FROM assignments a
                            JOIN truth t ON t.feedback_id = a.feedback_id JOIN themes th ON th.theme_id = a.theme_id""", conn)
        method = conn.execute("SELECT model FROM runs WHERE step = 'embed' ORDER BY id DESC LIMIT 1").fetchone()
    if df.empty:
        raise SystemExit("Run the pipeline first.")
    ari = adjusted_rand_score(df["truth"], df["theme_id"])
    nmi = normalized_mutual_info_score(df["truth"], df["theme_id"])
    purity = df.groupby("theme_id")["truth"].agg(lambda s: s.value_counts().iloc[0]).sum() / len(df)
    lines = ["| Incident | Items | Best cluster | Concentration |", "|---|---|---|---|"]
    for inc in INCIDENTS:
        sub = df[df["truth"] == inc]
        top = sub["label"].value_counts()
        lines.append(f"| {inc} | {len(sub)} | {top.index[0]} | {top.iloc[0] / len(sub):.0%} |")
    summary = f"Embeddings: {method['model'] if method else '?'}. ARI {ari:.2f}, NMI {nmi:.2f}, purity {purity:.0%}."
    print(summary)
    print("\n".join(lines))
    save_report("themes_eval", "Theme discovery vs ground truth", [summary, "\n".join(lines)])


if __name__ == "__main__":
    main()
