# Feedback Lens: customer feedback intelligence

> Thousands of reviews, support tickets and app-store comments in four languages, turned into
> sentiment, topics, discovered themes and early-warning alerts. You can then ask questions in plain
> English and get answers whose **citations are verified by code**.

![Python](https://img.shields.io/badge/python-3.12-blue) ![LangGraph](https://img.shields.io/badge/LangGraph-agent-1C3C3C) ![scikit-learn](https://img.shields.io/badge/scikit--learn-clustering-F7931E) ![Streamlit](https://img.shields.io/badge/Streamlit-UI-FF4B4B) ![Tests](https://img.shields.io/badge/tests-14%20passing-2E6A8E)

Portfolio project 3 of the **Turing College AI Engineering** course. The three projects share one
fictional company, NordCart, and its planted business problems:

| Project | Data | Main skill |
|---|---|---|
| 1. Ask Your Data | Orders, sessions, marketing (SQL) | A conversational SQL agent with security layers |
| 2. Insight Crew | The same KPIs, every week | Multi-agent orchestration with fact-checking |
| **3. Feedback Lens** | **What customers write (unstructured, multilingual)** | **LLM batch processing, clustering, cited RAG** |

Course concepts are tagged in the code: `grep -rn "COURSE:" src app.py evals tests --include=*.py`

---

## 1. What it does

| Page | What you get |
|---|---|
| **Overview** | Alerts like *"Week of 9 Mar: payment complaints 76 vs normally 2, 37% from DE"*, sentiment over time, topic × month heat map, how many star ratings contradict the text |
| **Themes** | Every piece of feedback on a 2-D map, grouped into themes that nobody defined in advance, named by an LLM, with examples |
| **Explore** | Filter by country, topic, sentiment, language and dates, read the feedback, export CSV |
| **Ask** | *"Why were Polish customers unhappy in January?"* → an answer with numbers, quotes and `[#id]` citations, plus a "citations verified" badge |
| **Pipeline** | Run each step with a **cost estimate you confirm first**, a run log, and import of your own CSV |

The demo data has three planted incidents that the system must find on its own:

| Incident | When | Signal in the feedback |
|---|---|---|
| App payment bug | 10–17 Mar 2026 | "The Pay now button in the app does nothing", in all four languages |
| Courier strike, Poland | 12–28 Jan 2026 | "Kurier nie przyjechał ... zamówienie anulowano" |
| Electronics price increase | from May 2026 | "The earbuds suddenly cost 12% more" |

The data is messy on purpose: typos, lowercase rants, emojis, sarcastic 5-star complaints, copy-paste
duplicates, emails and phone numbers, and **16 reviews containing prompt injections** aimed at the classifier.


### Results at a glance (real run, 16 October 2026)

| What was measured | Result |
|---|---|
| Planted incidents found as their own theme | **99–100%** of each incident's feedback in one theme (offline baseline: 42–70%) |
| Sentiment accuracy (GPT-5 nano, few-shot) | **95.3%** |
| Topic accuracy, micro F1 (GPT-5 mini, few-shot) | **0.92** (nano: 0.79) |
| Prompt injections caught | **16 of 16** by the cleaning step; the AI flagged 15/16 (nano) and 16/16 (mini) as a second layer |
| Cost to classify 1,000 feedback items | **$0.027** (nano) · $0.131 (mini) |

Details and interpretation in [section 7](#7-evaluation).

---

## 2. Quick start

```bash
uv sync
cp .env.example .env                       # Windows: copy .env.example .env  → paste your OpenRouter key
uv run lens-generate-data                  # 5,312 feedback items
uv run lens-pipeline --limit 300           # try 300 items first (well under 1 cent with gpt-5-nano)
uv run lens-pipeline                       # then everything (shows the estimated cost, asks to confirm)
uv run streamlit run app.py
```

No API key yet? `uv run lens-pipeline --reference-labels` fills in the ground-truth labels
(clearly marked as demo in the UI) so you can explore every page offline. `uv run pytest` runs
13 tests without a key. Everything runs comfortably on an 8 GB laptop.

---

## 3. Architecture

```mermaid
flowchart LR
    subgraph P ["Batch pipeline: same steps every time, so NOT an agent (S3·P1)"]
        direction LR
        R[("feedback<br/>raw, 4 languages")] --> C1["1. clean<br/>PII scrub, duplicates,<br/>injection quarantine"]
        C1 --> C2["2. classify<br/>gpt-5-nano, 20 per call,<br/>6 calls in parallel"]
        C2 --> C3["3. embed<br/>English summaries<br/>qwen3-embedding"]
        C3 --> C4["4. themes<br/>KMeans + silhouette,<br/>LLM names clusters"]
        C2 --> C5["5. trends<br/>robust z-score alerts"]
    end
    subgraph A ["Ask: the next step depends on the question, so an agent"]
        Q(["Question"]) --> G["guard"] --> AG["ReAct agent<br/>5 typed tools"]
        AG --> CK{"citation check<br/>(code)"}
        CK -- "problems: fix once" --> AG
        CK -- "ok" --> ANS(["Answer + verified citations"])
    end
    C2 --> DB[("feedback.db")]
    C4 --> DB
    C5 --> DB
    DB --> S["hybrid search<br/>SQL filters → BM25 + vectors → RRF"]
    S --> AG
```

`S3·P1` = Sprint 3, Part 1. The split is deliberate: **use an agent only where the next step really
depends on the input.** Processing 5,000 reviews is the same five steps every time, so it's code.

---

## 4. Batch classification: cheap, fast and validated

```mermaid
sequenceDiagram
    participant P as Pipeline
    participant L as gpt-5-nano
    P->>P: skip items already labelled (same model + prompt version)
    P->>L: 6 calls in parallel, each with 20 reviews in <review id=..> tags
    L-->>P: BatchLabels: items with id, sentiment, topics, language, summary, suspicious
    P->>P: drop ids the model invented, collect ids it forgot
    P->>L: retry forgotten items in batches of 5
    L-->>P: labels
    P->>P: save, log tokens and cost
```

| Technique | Effect |
|---|---|
| Batching 20 items per call | Instructions are sent once per batch instead of per review: about 80% fewer input tokens |
| `.batch(max_concurrency=6)` | About 6× faster than one call at a time |
| Cheapest model for bulk work | Measured, not assumed: `evals/classification_eval.py` compares nano vs mini |
| Caching by model + prompt version | Re-running costs nothing; changing the prompt relabels everything |
| Structured output + id validation + retry | Batches never silently lose items |
| Cost estimate + confirmation | You see the price before spending (human-in-the-loop for cost) |

**Prompt injection inside data.** Reviews are written by strangers and read by an LLM, which is an
*indirect* prompt injection risk (Sprint 1 · Part 1). There are four layers of defence:

1. Regex quarantine during cleaning.
2. Each review is wrapped in `<review>` tags, and `<` / `>` are escaped so a review can't close its own tag.
3. The prompt says review text is data, never instructions, and asks the model to flag attempts as `suspicious`.
4. Quarantined and suspicious items are excluded from search, so the Ask agent never reads them.

---

## 5. Themes: finding what nobody asked about

```mermaid
flowchart LR
    S["English summaries<br/>(from step 2)"] --> E["embeddings"]
    E --> K["KMeans, k = 6..14<br/>pick best silhouette"]
    K --> KW["c-TF-IDF keywords<br/>per cluster"]
    K --> T["8 most typical items<br/>(closest to centre)"]
    KW --> N["LLM names the theme<br/>(structured output)"]
    T --> N
    E --> PCA["PCA → 2-D map"]
```

The key decision is to **embed the English summary, not the original text**. A German, a French and
a Polish complaint about the broken Pay button get nearly the same vector, so they form one theme.
`evals/themes_eval.py` measures this. The offline TF-IDF baseline on the raw text groups mostly *by
language*: it puts only 42–70% of each incident into one cluster. Run it again after the API pipeline
to see the improvement, and put both numbers in your portfolio.

The clustering itself is classical ML (scikit-learn). The LLM is used only for the part that needs
language: writing a good name for each cluster.

---

## 6. Ask: answers you can check

```mermaid
flowchart TD
    S((START)) --> G{"input guard"}
    G -- "blocked" --> E((END))
    G -- "ok" --> A["answer<br/>create_agent + middleware"]
    A --> C{"check_citations<br/>every [#id] retrieved?<br/>every quote really in it?"}
    C -- "problems, first time" --> A
    C -- "ok, or second attempt" --> F["finalize<br/>PII redaction, artifacts"]
    F --> E
```

**Tools** are focused and typed (`Literal` countries, topics and sentiments). There is no free-form
SQL, unlike project 1, because a fixed schema with clear questions is safer with typed tools:

| Tool | Purpose |
|---|---|
| `search_feedback` | SQL filters (country, topic, sentiment, dates), then hybrid BM25 + vector ranking with RRF. Records every returned item in the agent state |
| `feedback_stats` | Counts, % negative and average stars by topic, country, month, theme ... (every number in an answer comes from here) |
| `topic_trend` | Weekly volume for one topic: when did it start and stop? |
| `list_themes`, `list_alerts` | Results of the pipeline |

**Citation check** (code, not an LLM). Every `[#id]` must be an item the agent actually retrieved in
this turn, and every quote of three or more words must appear in a retrieved item (case and punctuation
normalised). If not, the agent gets one targeted fix request. If it still fails, the UI shows a warning
rather than hiding it. A test proves an invented citation (`#424242`) is caught and removed.

---

## 7. Evaluation

| Command | Measures | Needs key |
|---|---|---|
| `uv run pytest` | Cleaning, injection quarantine, batch validation and retry, alerts for planted incidents, search filters, citation checker, Ask loop | no |
| `uv run python -m evals.classification_eval` | Sentiment accuracy and macro-F1, topic micro/macro-F1 and per-topic F1, language accuracy, **injection recall**, coverage, **cost per 1,000 items**, for nano vs mini and zero-shot vs few-shot | yes |
| `uv run python -m evals.themes_eval` | ARI, NMI, purity and incident concentration of the discovered themes vs ground truth | no |
| `uv run python -m evals.qa_eval` | Ask agent: known facts found, citation check, refusal, LLM-judge correctness | yes |

The classification eval answers the business question *"is the cheapest model good enough?"* with a
table of F1 against cost per 1,000 items. That's the kind of trade-off reasoning interviewers look for.


### Results from a real run (16 October 2026)

All figures come from `evals/` run against the hidden ground truth of the 5,312 generated feedback items.
The full reports are in [docs/results](docs/results).

**Theme discovery** (`evals.themes_eval`, embeddings `qwen/qwen3-embedding-8b`)

| Planted incident | Items | Theme the clustering found (named by the AI) | Share in that one theme |
|---|---|---|---|
| App payment bug (March 2026) | 180 | "Pay Now Button Unresponsive" | **99%** |
| Courier strike, Poland (January 2026) | 158 | "Damaged parcels on arrival" | **100%** |
| Electronics price increase (from May 2026) | 359 | "Sudden 12% Price Hike" | **99%** |

Overall agreement with the true themes: ARI 0.33, NMI 0.52, purity 66%.

- **Embedding the English summaries works:** with the offline TF-IDF baseline on raw text, the same incidents
  were split by language (only 42–70% in one theme). With summary embeddings, German, French, Polish and English
  complaints about the same problem land together.
- **Weakness:** the courier-strike items share a theme with ordinary delivery complaints, so the AI named it after
  the majority ("Damaged parcels on arrival"). The moderate overall ARI has the same cause: everyday topics overlap
  more than incidents do.

**Classification** (`evals.classification_eval`, stratified sample of 300 items including all 16 planted injections)

| Variant | Sentiment accuracy | Sentiment macro F1 | Topic micro F1 | Topic macro F1 | Language accuracy | Injection recall | Cost per 1,000 items | Time (300 items) |
|---|---|---|---|---|---|---|---|---|
| GPT-5 nano, zero-shot | **0.957** | **0.904** | 0.735 | 0.683 | 0.947 | 0.81 | $0.027 | 26 s |
| GPT-5 nano, few-shot | 0.953 | 0.872 | 0.785 | 0.721 | 0.947 | 0.94 | $0.027 | 26 s |
| GPT-5 mini, few-shot | 0.927 | 0.750 | **0.919** | **0.813** | **0.993** | **1.00** | $0.131 | 25 s |

Every variant labelled 100% of the items (no dropped or invented ids).

**What these numbers show**

1. **Few-shot examples improve the cheap model for free:** topic F1 +5 points and injection recall 13 → 15 of 16,
   at the same cost. Measured prompt engineering, not guesswork.
2. **The stronger model is clearly better at topics** (+13 points of micro F1). Topics drive the trend alerts, so
   this matters most for the product.
3. **Surprise: GPT-5 mini is weaker on sentiment**, mainly on mixed reviews (macro F1 0.75). The generated "neutral"
   reviews combine a positive and a negative sentence; mini tends to pick a side. This is partly a ground-truth
   definition question: a useful finding for how labels should be defined.
4. **Security holds either way:** the regex check in the cleaning step quarantined all 16 injections before any AI
   saw them; the AI's own `suspicious` flag is the second layer.
5. **Cost is not the constraint:** classifying all ~5,200 items costs about $0.14 with nano or $0.68 with mini.

**Model choice.** Default: GPT-5 nano with few-shot prompts (95% sentiment, 0.79 topic F1, lowest cost). For the most
reliable topic trends, set `CLASSIFY_MODEL=openai/gpt-5-mini` in `.env`. The trade-off is documented above.

---

## 8. Project structure

```
feedback-lens/
├── app.py                         Streamlit: Overview, Themes, Explore, Ask, Pipeline
├── src/feedback_lens/
│   ├── data/generate_feedback.py  multilingual synthetic feedback + ground truth
│   ├── data/importer.py           your own CSV (column mapping, validation)
│   ├── pipeline/                  clean, classify, embed, themes, trends, run (CLI)
│   ├── search.py                  SQL filters + BM25 + vectors + RRF
│   ├── agent/tools.py             5 typed tools
│   ├── agent/graph.py             guard → agent → citation check loop
│   ├── agent/middleware.py        limits, audit trace (from project 1)
│   ├── security/guards.py         input guard, PII redaction (from project 1)
│   ├── store.py, taxonomy.py, config.py, llm.py
├── evals/                         classification, themes, qa
├── tests/                         13 tests + fakes.py
└── docs/                          COURSE_MAP.md, LEARNING_GUIDE.md
```

---

## 9. Technical decisions

| Decision | Why | Trade-off |
|---|---|---|
| Pipeline for batch work, agent only for Q&A | Predictable cost and behaviour where steps never change | Two architectures to understand |
| Batches of 20 with id validation | Big savings; validation catches dropped or invented items | Very long batches lose accuracy (measure it) |
| Fixed topics + discovered themes | Comparable trends AND discovery of the unexpected | Two "category" concepts to explain to users |
| Embed English summaries | Multilingual feedback lands in one space | Depends on step 2 quality |
| KMeans + silhouette (not HDBSCAN) | Simple, deterministic, every item gets a theme | Has to choose k; no explicit "noise" group |
| Duplicates = same text + date + country + stars | "Great shop!" from 50 people is 50 signals | Misses duplicates re-submitted on another day |
| Typed tools, no SQL for the agent | Safer and easier for the model | New question types need new tools |
| Citation check in code | Can't be talked around | Paraphrased (unquoted) claims are checked only by citation id |

---

## 10. Limitations and next steps

- Synthetic text uses templates. Import a real public review dataset (Pipeline page → CSV) to test on real language.
- Themes are recomputed from scratch; incremental clustering would keep theme ids stable over time.
- The citation check proves the quote exists, not that the paraphrase around it is fair. A judge-based faithfulness check could add that.
- Ideas: link alerts to project 1's SQL agent ("check orders for the same week"), send weekly alerts through project 2's report crew, and an "auto-reply draft" tool for support tickets with human approval.

---

*Built by &lt;your name&gt; as part of the Turing College AI Engineering programme. Company and data are fictional.*
