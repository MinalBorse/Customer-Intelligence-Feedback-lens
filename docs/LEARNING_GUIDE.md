# Learning guide

1. **Run it offline** (20 min): `uv run lens-pipeline --reference-labels`, then the app. Read the Overview alerts.
2. **The data** (30 min): `data/generate_feedback.py`. Find the three incidents and the messiness (typos, PII, injections).
   Exercise: add a fourth incident (e.g. "voucher codes rejected in FR in June 2026") and check that an alert fires.
3. **Cleaning** (30 min): `pipeline/clean.py`. Why does the duplicate key include date, country and stars?
4. **Batch classification** (1 h): `pipeline/classify.py`. Run `uv run lens-pipeline --limit 200` with your key.
   Exercise: change `BATCH_SIZE` to 5 and 50; compare cost and coverage in the run log.
5. **Themes** (45 min): `pipeline/embed.py`, `pipeline/themes.py`. Run `evals.themes_eval` after a TF-IDF run and after
   an API run. Explain the difference in "incident concentration".
6. **Search and the agent** (1 h): `search.py`, `agent/tools.py`, `agent/graph.py`, `tests/test_ask.py`.
   Exercise: add a `compare_countries(topic)` tool and a test for it.
7. **Evaluation** (1 h): run `evals.classification_eval`. Is gpt-5-nano good enough? Where does it fail (per-topic F1)?
8. **Your own data** (30 min): import a public review CSV on the Pipeline page and run the pipeline on it.

## Interview questions
1. Why is the batch part a pipeline and the Q&A part an agent?
2. How do you stop a review from hijacking the classifier? Name all the layers.
3. Why embed the English summary instead of the original text?
4. How is batch classification made cheap, and how do you know it is still accurate?
5. How do you prove a cited quote is real?
