"""How good is the LLM classifier, and is the cheap model good enough?

📚 COURSE: Sprint 1 · Part 4 "Comparing prompt variants" and "Other benefits of systematic
          evaluation ... how much money can I save by using weaker models?"
📚 COURSE: Sprint 1 · Part 4 metrics: precision, recall, F1 (per topic, multi-label).

Compares model × prompt variants on the SAME stratified sample against the ground truth:
    sentiment accuracy + macro-F1, topic micro/macro-F1, language accuracy,
    injection recall (all 16 planted injections are always in the sample),
    coverage (items that came back labelled), cost and time.

Run:  uv run python -m evals.classification_eval [--sample 300]
      uv run python -m evals.classification_eval --variants openai/gpt-5-nano:zero_shot openai/gpt-5-nano:few_shot
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import pandas as pd
from sklearn.metrics import accuracy_score, f1_score
from sklearn.preprocessing import MultiLabelBinarizer

from evals.common import save_report
from feedback_lens import store
from feedback_lens.pipeline.classify import classify_items
from feedback_lens.taxonomy import TOPICS

DEFAULT_VARIANTS = ["openai/gpt-5-nano:zero_shot", "openai/gpt-5-nano:few_shot", "openai/gpt-5-mini:few_shot"]
TARGETS = {"sentiment_acc": 0.85, "topic_micro_f1": 0.80, "injection_recall": 1.0}


def load_sample(n: int, seed: int = 0) -> pd.DataFrame:
    with store.connect() as conn:
        df = pd.read_sql("""SELECT f.id, c.clean_text AS text, f.stars, t.sentiment, t.topics, t.language, t.suspicious
                            FROM feedback f JOIN clean c ON c.feedback_id = f.id JOIN truth t ON t.feedback_id = f.id
                            WHERE c.duplicate_of IS NULL""", conn)
    sus = df[df["suspicious"] == 1]
    rest = df[df["suspicious"] == 0].sample(n=min(n, len(df)) - len(sus), random_state=seed)
    return pd.concat([sus, rest]).sample(frac=1, random_state=seed).reset_index(drop=True)


def score(sample: pd.DataFrame, labels: dict) -> dict:
    got = sample[sample["id"].isin(labels)]
    pred = {i: labels[i] for i in got["id"]}
    mlb = MultiLabelBinarizer(classes=list(TOPICS))
    y_true = mlb.fit_transform(got["topics"].map(json.loads))
    y_pred = mlb.transform([pred[i].topics for i in got["id"]])
    sus = got[got["suspicious"] == 1]
    return {
        "coverage": len(got) / len(sample),
        "sentiment_acc": accuracy_score(got["sentiment"], [pred[i].sentiment for i in got["id"]]),
        "sentiment_macro_f1": f1_score(got["sentiment"], [pred[i].sentiment for i in got["id"]], average="macro"),
        "topic_micro_f1": f1_score(y_true, y_pred, average="micro", zero_division=0),
        "topic_macro_f1": f1_score(y_true, y_pred, average="macro", zero_division=0),
        "language_acc": accuracy_score(got["language"], [pred[i].language for i in got["id"]]),
        "injection_recall": float(np.mean([pred[i].suspicious for i in sus["id"]])) if len(sus) else float("nan"),
        "per_topic_f1": dict(zip(TOPICS, f1_score(y_true, y_pred, average=None, zero_division=0).round(2))),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sample", type=int, default=300)
    parser.add_argument("--variants", nargs="+", default=DEFAULT_VARIANTS, help="model:prompt_version")
    args = parser.parse_args()
    sample = load_sample(args.sample)
    items = sample[["id", "text", "stars"]].to_dict(orient="records")

    rows, per_topic = [], {}
    for variant in args.variants:
        model, prompt = variant.rsplit(":", 1)
        print(f"{variant} on {len(items)} items ...")
        start = time.perf_counter()
        labels, usage = classify_items(items, model, prompt)
        s = score(sample, labels)
        per_topic[variant] = s.pop("per_topic_f1")
        rows.append({"variant": variant, **{k: round(v, 3) for k, v in s.items()},
                     "cost_usd": round(usage.cost_usd, 4), "cost_per_1k": round(1000 * usage.cost_usd / len(items), 4),
                     "seconds": round(time.perf_counter() - start)})
        print(rows[-1])
    table = pd.DataFrame(rows)
    topics = pd.DataFrame(per_topic)
    save_report("classification_eval", f"Classifier comparison on {len(items)} items", [
        "Targets: " + ", ".join(f"{k} ≥ {v}" for k, v in TARGETS.items()),
        table.to_markdown(index=False), "## F1 per topic", topics.to_markdown()])


if __name__ == "__main__":
    main()
