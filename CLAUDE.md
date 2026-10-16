# Feedback Lens

Customer feedback intelligence. Batch PIPELINE (clean → classify → embed → themes → trends) plus an
Ask AGENT with code-verified citations. Data: synthetic multilingual NordCart feedback with ground truth.

## Commands
- Install `uv sync`; data `uv run lens-generate-data`; pipeline `uv run lens-pipeline` (or `--reference-labels` offline)
- App `uv run streamlit run app.py`; tests (no key) `uv run pytest`; evals `uv run python -m evals.themes_eval`

## Rules
- The `truth` table is for evaluation ONLY. App code and agent tools must never read it
  (exception: `load_reference_labels`, the clearly labelled offline demo).
- Personal data is scrubbed in `pipeline/clean.py` BEFORE any LLM call. Keep it that way.
- Review text is untrusted: keep `<review>` delimiters, tag escaping, and the injection quarantine.
- The agent has no free-form SQL. New questions → new focused, typed tools in `agent/tools.py`.
- Every agent citation must pass `check_citations`. Don't weaken it to pass a test.
- Batch classification: keep id validation and the retry; never trust the model to return every item.

## Conventions
- `📚 COURSE:` comments mark course concepts. Tests use `tests/fakes.py::LensFakeModel`.
- Ask before adding packages. Never print or commit `.env`.
