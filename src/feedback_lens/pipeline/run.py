"""Run the whole pipeline: clean → classify → embed → themes → trends.

    uv run lens-pipeline                        # everything, with your API key
    uv run lens-pipeline --limit 300            # try it on 300 items first (cents)
    uv run lens-pipeline --model openai/gpt-5-mini --prompt zero_shot
    uv run lens-pipeline --reference-labels     # DEMO without API key: uses the ground truth as labels

Why is this a PIPELINE and not an agent?
📚 COURSE: Sprint 3 · Part 1 "If the next step is always predetermined by the developer, it is a
          pipeline". Processing 5,000 reviews is the same steps every time; an agent deciding the
          order would add cost and unpredictability for no benefit. The agent lives where the
          next step genuinely depends on the question: the Ask page (agent/graph.py).
"""

from __future__ import annotations

import argparse

from feedback_lens.config import settings
from feedback_lens.pipeline.classify import DEFAULT_PROMPT_VERSION, estimate_cost, load_reference_labels, run_classify
from feedback_lens.pipeline.clean import run_clean
from feedback_lens.pipeline.embed import run_embed
from feedback_lens.pipeline.themes import run_themes
from feedback_lens.pipeline.trends import run_trends
from feedback_lens.store import counts


def main() -> None:
    parser = argparse.ArgumentParser(description="Feedback Lens batch pipeline")
    parser.add_argument("--model", default=settings.classify_model)
    parser.add_argument("--prompt", default=DEFAULT_PROMPT_VERSION, choices=["zero_shot", "few_shot"])
    parser.add_argument("--limit", type=int)
    parser.add_argument("--reference-labels", action="store_true")
    parser.add_argument("--yes", action="store_true", help="skip the cost confirmation")
    args = parser.parse_args()

    print("1/5 clean   ", run_clean())
    if args.reference_labels:
        print("2/5 classify  (demo) reference labels loaded:", load_reference_labels())
    else:
        if not settings.has_api_key:
            raise SystemExit("No OPENROUTER_API_KEY. Add it to .env or use --reference-labels for an offline demo.")
        n = counts()["clean"] if not args.limit else args.limit
        est = estimate_cost(n, args.model, args.prompt)
        print(f"2/5 classify  up to {n:,} items with {args.model} ({args.prompt}), estimated ≤ ${est:.3f}")
        if not args.yes and input("Continue? [y/N] ").strip().lower() != "y":
            raise SystemExit("Stopped.")
        print("              ", run_classify(args.model, args.prompt, args.limit,
                                             on_progress=lambda d, t: print(f"\r              {d}/{t}", end="")))
    print("3/5 embed   ", run_embed())
    print("4/5 themes  ", run_themes())
    print("5/5 trends  ", run_trends())
    print("Done. Start the app: uv run streamlit run app.py")


if __name__ == "__main__":
    main()
