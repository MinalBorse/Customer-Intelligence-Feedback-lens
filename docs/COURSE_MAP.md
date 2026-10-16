# Course concept map

`grep -rn "COURSE:" src app.py evals tests --include=*.py` lists every tagged spot.

| Sprint · Part | Concept | File | Look at |
|---|---|---|---|
| S1·P1 | Prompt injection (indirect, inside data) | `pipeline/clean.py`, `pipeline/classify.py`, `search.py` | regex quarantine, `<review>` delimiters + escaping, `suspicious` flag, excluded from search |
| S1·P1 | Multilingual weaknesses, tokenisation | `data/generate_feedback.py`, `pipeline/embed.py` | 4 languages, English summaries unify them |
| S1·P2 | Privacy: scrub before sending | `pipeline/clean.py` | `redact_pii` before any LLM call |
| S1·P2 | OpenRouter, models, pricing endpoint | `llm.py`, `config.py`, `classify.estimate_cost` | |
| S1·P3 | Zero-shot vs few-shot | `pipeline/classify.py` | `PROMPT_VERSIONS` |
| S1·P3 | Structured output | `pipeline/classify.py`, `pipeline/themes.py` | `BatchLabels`, `ThemeName` |
| S1·P4 | Evaluation dataset with ground truth, F1, variant comparison, cost per variant | `evals/classification_eval.py` | |
| S1·P4 | LLM-as-a-judge | `evals/qa_eval.py` | |
| S1·P5 | CLAUDE.md | `CLAUDE.md` | |
| S1·P6 | Price of the prompt shown to the user | `app.py` Pipeline page | confirm checkbox |
| S2·P2 | Embeddings, cosine similarity | `pipeline/embed.py` | unit vectors, dot product |
| S2·P2 | BM25 + vectors + RRF (hybrid) | `search.py` | `search()` |
| S2·P3 | Faithfulness / grounding | `agent/graph.py` | `check_citations()` |
| S2·P4 | Function calling, focused typed tools, ToolRuntime | `agent/tools.py` | `Literal` params, `retrieved` state |
| S2·P4 | create_agent + checkpointer | `agent/graph.py` | `answer` node, `SqliteSaver` |
| S2·P5 | Source citations, progress indicators | `app.py` | Ask page, progress bar |
| S3·P1 | Pipeline vs agent (when NOT to use an agent) | `pipeline/run.py` docstring | |
| S3·P2 | Custom state with reducer (`operator.or_`), middleware | `agent/graph.py`, `agent/middleware.py` | |
| S3·P3 | StateGraph, conditional edges, cycle (fix loop) | `agent/graph.py` | `after_check` |
| S3·P4 | HITL for costly actions | `app.py` | classification confirmation |
| S3·P5 | Graceful degradation | `search.py`, `pipeline/embed.py`, `pipeline/themes.py` | BM25-only, TF-IDF, keyword labels |
| S3·P5 | Choosing models per job | `config.py` | nano for bulk, mini for the agent |
