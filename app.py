"""Feedback Lens: Streamlit app with five pages.

    Overview   alerts, sentiment over time, topic heat map
    Themes     discovered clusters on a 2-D map, with examples
    Explore    filter and read individual feedback, export CSV
    Ask        chat with the analyst agent; every citation is verified by code
    Pipeline   run the batch steps (with a cost estimate you confirm first), import your own CSV

Run with:  uv run streamlit run app.py
"""

from __future__ import annotations

import json
import uuid

import openai
import pandas as pd
import plotly.express as px
import streamlit as st
from langchain_core.messages import AIMessage, HumanMessage

from feedback_lens import store
from feedback_lens.agent.graph import build_ask_graph, get_checkpointer
from feedback_lens.config import AVAILABLE_CHAT_MODELS, settings
from feedback_lens.llm import MissingApiKeyError
from feedback_lens.search import Filters, filtered_items
from feedback_lens.taxonomy import TOPICS

st.set_page_config(page_title="Feedback Lens", page_icon="🔍", layout="wide")
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=IBM+Plex+Sans:wght@400;500;600&display=swap');
html, body, [class*="st-"], button, input, textarea { font-family: 'IBM Plex Sans', 'Segoe UI', sans-serif; }
.block-container { max-width: 1150px; padding-top: 2rem; }
h1 { font-weight: 600; letter-spacing: -0.02em; }
.alert { border-left: 4px solid #D98E04; background: #FBEFD5; padding: 0.6rem 0.9rem; border-radius: 4px;
         margin-bottom: 0.5rem; color: #18212B; }
.tag { display:inline-block; padding:1px 8px; border-radius:4px; font-size:0.8rem; margin-right:6px; }
.tag.ok { background:#E3ECF2; color:#234F69; } .tag.warn { background:#FBEFD5; color:#7A5203; }
</style>""", unsafe_allow_html=True)

SENTIMENT_COLORS = {"positive": "#4E9F8F", "neutral": "#9AA6B2", "negative": "#D98E04"}
COUNTRIES = ["DE", "AT", "CH", "NL", "FR", "PL"]


# ---------------------------------------------------------------------------
# Shared helpers
# ---------------------------------------------------------------------------
@st.cache_resource(show_spinner="Generating demo feedback ...")
def ensure_data() -> None:
    if not settings.db_path.exists():
        from feedback_lens.data.generate_feedback import generate, write
        write(*generate())


@st.cache_resource
def ask_graph(model: str):
    return build_ask_graph(checkpointer=get_checkpointer(), model=model)


@st.cache_data(ttl=60)
def all_items() -> pd.DataFrame:
    return filtered_items(Filters(include_suspicious=False))


def label_source() -> str | None:
    with store.connect() as conn:
        row = conn.execute("SELECT model FROM labels LIMIT 1").fetchone()
    return row["model"] if row else None


def needs_pipeline() -> bool:
    if store.counts().get("labels", 0) == 0:
        st.info("No feedback has been analysed yet. Open **Pipeline** in the sidebar and run it "
                "(or load the demo labels if you have no API key).")
        return True
    if label_source() == "reference-truth":
        st.caption("Demo mode: labels come from the dataset's ground truth, not from a model. "
                   "Run the classification step on the Pipeline page to see real model output.")
    return False


def style(fig, height=340):
    fig.update_layout(height=height, margin={"l": 10, "r": 10, "t": 40, "b": 10}, plot_bgcolor="white",
                      paper_bgcolor="white", legend={"title": None, "orientation": "h", "y": -0.18},
                      font={"family": "IBM Plex Sans, Segoe UI, sans-serif", "color": "#5B6875"})
    fig.update_xaxes(showgrid=False, title=None)
    fig.update_yaxes(gridcolor="#DCE2E7", title=None)
    return fig


# ---------------------------------------------------------------------------
# Pages
# ---------------------------------------------------------------------------
def page_overview() -> None:
    st.title("What customers are telling us")
    if needs_pipeline():
        return
    df = all_items()
    mismatch = ((df["stars"] >= 4) & (df["sentiment"] == "negative")) | ((df["stars"] <= 2) & (df["sentiment"] == "positive"))
    with store.connect() as conn:
        blocked = conn.execute("SELECT COUNT(*) FROM clean WHERE injection_flag = 1").fetchone()[0]
        alerts = pd.read_sql("SELECT * FROM alerts ORDER BY week DESC", conn)
    c = st.columns(4)
    c[0].metric("Feedback analysed", f"{len(df):,}")
    c[1].metric("Negative", f"{100 * (df['sentiment'] == 'negative').mean():.0f}%")
    c[2].metric("Stars contradict the text", f"{mismatch.sum():,}", help="e.g. 5 stars with a complaint: sarcasm or misclicks")
    c[3].metric("Quarantined (prompt injection)", blocked)

    st.subheader("Alerts")
    if alerts.empty:
        st.caption("No unusual spikes.")
    for _, a in alerts.head(6).iterrows():
        st.markdown(f"<div class='alert'><b>Week of {a['week']}: {a['topic'].replace('_', ' ')}</b>: "
                    f"{a['negative_count']} negative items, normally about {a['expected']:.0f}. "
                    f"{100 * a['top_country_share']:.0f}% from {a['top_country']}.</div>", unsafe_allow_html=True)

    dates = pd.to_datetime(df["created_at"])
    weekly = df.assign(week=(dates - pd.to_timedelta(dates.dt.weekday, unit="D")).dt.date) \
        .groupby(["week", "sentiment"]).size().reset_index(name="items")
    st.plotly_chart(style(px.area(weekly, x="week", y="items", color="sentiment", title="Feedback per week",
                                  color_discrete_map=SENTIMENT_COLORS)), key="weekly")

    neg = df[df["sentiment"] == "negative"].assign(topic=lambda d: d["topics"].map(json.loads)).explode("topic")
    neg["month"] = neg["created_at"].str[:7]
    heat = neg.groupby(["topic", "month"]).size().unstack(fill_value=0)
    fig = px.imshow(heat, aspect="auto", color_continuous_scale=["#FFFFFF", "#F3D9A0", "#D98E04", "#7A5203"],
                    title="Negative mentions per topic and month")
    st.plotly_chart(style(fig, 330), key="heat")


def page_themes() -> None:
    st.title("Themes found in the feedback")
    if needs_pipeline():
        return
    with store.connect() as conn:
        themes = pd.read_sql("SELECT * FROM themes ORDER BY size DESC", conn)
        points = pd.read_sql("""SELECT a.x, a.y, t.label AS theme, COALESCE(l.summary_en, c.clean_text) AS text
                                FROM assignments a JOIN themes t ON t.theme_id = a.theme_id
                                JOIN clean c ON c.feedback_id = a.feedback_id
                                LEFT JOIN labels l ON l.feedback_id = a.feedback_id""", conn)
    if themes.empty:
        st.info("Run the Themes step on the Pipeline page.")
        return
    st.caption("Each dot is one piece of feedback. Similar feedback lands close together, in any language. "
               "Groups were found by clustering; names were written by an LLM from typical examples.")
    sample = points.sample(min(3000, len(points)), random_state=0)
    sample["text"] = sample["text"].str.slice(0, 90)
    fig = px.scatter(sample, x="x", y="y", color="theme", hover_data={"text": True, "x": False, "y": False},
                     color_discrete_sequence=px.colors.qualitative.Safe)
    fig.update_traces(marker={"size": 5, "opacity": 0.7})
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    st.plotly_chart(style(fig, 460), key="scatter")

    table = themes.assign(keywords=themes["keywords"].map(lambda k: ", ".join(json.loads(k))),
                          negative=(100 * themes["negative_share"]).round(0).astype(int).astype(str) + "%")
    st.dataframe(table[["label", "size", "negative", "description", "keywords"]], hide_index=True)
    choice = st.selectbox("Read examples from a theme", themes["label"])
    df = all_items()
    examples = df[df["theme"] == choice].sample(min(6, (df["theme"] == choice).sum()), random_state=1)
    for _, r in examples.iterrows():
        st.markdown(f"> {r['text']}  \n<small>#{r['id']}, {r['created_at']}, {r['country']}, {r['sentiment']}</small>",
                    unsafe_allow_html=True)


def page_explore() -> None:
    st.title("Explore feedback")
    if needs_pipeline():
        return
    c = st.columns(4)
    f = Filters(country=c[0].selectbox("Country", [None, *COUNTRIES]),
                topic=c[1].selectbox("Topic", [None, *TOPICS]),
                sentiment=c[2].selectbox("Sentiment", [None, "positive", "neutral", "negative"]),
                language=c[3].selectbox("Language", [None, "en", "de", "fr", "pl"]))
    d1, d2, d3 = st.columns([1, 1, 2])
    f.date_from = str(d1.date_input("From", value=pd.Timestamp("2025-01-01")))
    f.date_to = str(d2.date_input("To", value=pd.Timestamp("2026-09-30")))
    f.include_suspicious = d3.toggle("Include quarantined items", help="Items that look like prompt injections")
    query = st.text_input("Contains text (optional)")
    df = filtered_items(f)
    if query:
        df = df[df["text"].str.contains(query, case=False, regex=False) |
                df["summary_en"].fillna("").str.contains(query, case=False, regex=False)]
    st.caption(f"{len(df):,} items")
    view = df[["id", "created_at", "country", "stars", "sentiment", "topics", "language", "theme", "text", "summary_en"]]
    st.dataframe(view, hide_index=True, height=480)
    st.download_button("Download CSV", view.to_csv(index=False), file_name="feedback_export.csv")


def page_ask() -> None:
    st.title("Ask about your customers")
    if needs_pipeline():
        return
    s = st.session_state
    s.setdefault("ask_thread", uuid.uuid4().hex)
    s.setdefault("ask_model", settings.chat_model)
    top = st.columns([3, 1])
    top[0].caption("Answers cite real feedback like [#1234]. Code checks that every cited item was actually "
                   "retrieved and every quote really appears in it.")
    if top[1].button("New conversation"):
        s.ask_thread = uuid.uuid4().hex
        st.rerun()
    graph = ask_graph(s.ask_model)
    config = {"configurable": {"thread_id": s.ask_thread}}
    values = graph.get_state(config).values or {}
    arts = {a["message_id"]: a for a in values.get("artifacts", [])}

    if not values.get("messages"):
        for q in ["What went wrong with payments in the app in March 2026?",
                  "What do Polish customers complain about in January 2026?",
                  "Which themes have the most negative feedback, and what do people say?",
                  "How do customers feel about electronics prices since May 2026?"]:
            if st.button(q, key=f"ex-{q}"):
                s.ask_question = q
                st.rerun()
    for m in values.get("messages", []):
        role = "user" if isinstance(m, HumanMessage) else "assistant"
        with st.chat_message(role):
            st.markdown(m.content)
            if isinstance(m, AIMessage) and m.id in arts and "citation_check" in arts[m.id]:
                a = arts[m.id]
                chk = a["citation_check"]
                if chk["ok"]:
                    n = len(chk["cited"])
                    st.markdown(f"<span class='tag ok'>{n} citation{'s' if n != 1 else ''} verified</span>"
                                f"<small>{a['usage'].get('cost_usd', 0):.4f} USD</small>", unsafe_allow_html=True)
                else:
                    st.markdown("<span class='tag warn'>Citation check failed</span>", unsafe_allow_html=True)
                    st.caption(f"Unknown ids: {chk['unknown_ids']}  Unverified quotes: {chk['unverified_quotes']}")
                if a["cited_items"]:
                    with st.expander(f"Cited feedback ({len(a['cited_items'])})"):
                        for fid, text in a["cited_items"].items():
                            st.markdown(f"**#{fid}** {text}")
                if a.get("trace"):
                    with st.expander(f"Agent steps ({len(a['trace'])})"):
                        st.dataframe(pd.DataFrame(a["trace"])[["tool", "status", "ms"]], hide_index=True)

    question = st.chat_input("Ask about complaints, themes, countries, trends ...") or s.pop("ask_question", None)
    if question:
        with st.chat_message("user"):
            st.markdown(question)
        with st.spinner("Searching feedback and checking citations ..."):
            try:
                graph.invoke({"messages": [HumanMessage(question)]}, config)
            except MissingApiKeyError as err:
                st.error(str(err))
                return
            except openai.APIError as err:
                st.error(f"OpenRouter error: {err.__class__.__name__}. Check your key, credit and connection.")
                return
        st.rerun()


def page_pipeline() -> None:
    from feedback_lens.pipeline.classify import estimate_cost, load_reference_labels, run_classify
    from feedback_lens.pipeline.clean import run_clean
    from feedback_lens.pipeline.embed import run_embed
    from feedback_lens.pipeline.themes import run_themes
    from feedback_lens.pipeline.trends import run_trends

    st.title("Pipeline")
    st.caption("Clean → classify → embed → themes → trends. Every step can be re-run; finished work is cached.")
    counts = store.counts()
    cols = st.columns(5)
    for col, key in zip(cols, ["feedback", "clean", "labels", "themes", "alerts"]):
        col.metric(key.capitalize(), f"{counts.get(key, 0):,}")

    with st.container(border=True):
        st.markdown("**1. Clean**: remove personal data, mark duplicates, quarantine prompt injections. Free.")
        if st.button("Run cleaning"):
            st.success(run_clean())
            st.cache_data.clear()

    with st.container(border=True):
        st.markdown("**2. Classify** sentiment, topics, language and an English summary with an LLM.")
        c1, c2, c3 = st.columns(3)
        model = c1.selectbox("Model", list(AVAILABLE_CHAT_MODELS), format_func=lambda m: AVAILABLE_CHAT_MODELS[m])
        prompt = c2.selectbox("Prompt", ["few_shot", "zero_shot"])
        limit = c3.number_input("Max items (0 = all)", min_value=0, value=0, step=100)
        todo = counts.get("clean", 0) if not limit else int(limit)
        est = estimate_cost(todo, model, prompt)
        # 📚 COURSE: Sprint 3 · Part 4 HITL for a costly action: show the price, require confirmation.
        ok = st.checkbox(f"Classify up to {todo:,} items, estimated cost about ${est:.3f}")
        if st.button("Run classification", disabled=not ok or not settings.has_api_key):
            bar = st.progress(0.0, text="Classifying ...")
            result = run_classify(model, prompt, limit or None,
                                  on_progress=lambda d, t: bar.progress(min(d / max(t, 1), 1.0), text=f"{d}/{t}"))
            st.success(f"Labelled {result['labelled']:,} items for ${result['cost_usd']:.4f}")
            st.cache_data.clear()
        if not settings.has_api_key:
            st.caption("No API key: you can explore the app with the dataset's reference labels instead.")
        if st.button("Load reference labels (demo, no API key)"):
            st.success(f"{load_reference_labels():,} reference labels loaded")
            st.cache_data.clear()

    with st.container(border=True):
        st.markdown("**3–5. Embed, find themes, detect trends.** Embeddings cost a fraction of a cent.")
        name_with_llm = st.toggle("Name themes with an LLM", value=settings.has_api_key, disabled=not settings.has_api_key)
        if st.button("Run steps 3 to 5"):
            with st.status("Running ...") as status:
                status.write(f"Embeddings: {run_embed()}")
                status.write(f"Themes: {run_themes(use_llm=name_with_llm)['themes']}")
                status.write(f"Trends: {run_trends()}")
                status.update(label="Done", state="complete")
            st.cache_data.clear()

    with st.container(border=True):
        st.markdown("**Use your own data.** Upload a CSV with at least a text column (e.g. product reviews).")
        upload = st.file_uploader("CSV file", type="csv")
        if upload:
            raw = pd.read_csv(upload)
            st.dataframe(raw.head(5))
            m1, m2, m3, m4 = st.columns(4)
            text_col = m1.selectbox("Text column", raw.columns)
            date_col = m2.selectbox("Date column", [None, *raw.columns])
            country_col = m3.selectbox("Country column", [None, *raw.columns])
            stars_col = m4.selectbox("Rating column (1-5)", [None, *raw.columns])
            if st.checkbox("Replace the current data with this file") and st.button("Import"):
                from feedback_lens.data.importer import import_dataframe
                n = import_dataframe(raw, text_col, date_col, country_col, stars_col)
                st.success(f"Imported {n:,} rows. Now run the pipeline steps above.")
                st.cache_data.clear()

    with store.connect() as conn:
        runs = pd.read_sql("SELECT started_at, step, items, seconds, cost_usd, model, note FROM runs ORDER BY id DESC LIMIT 20", conn)
    if not runs.empty:
        st.subheader("Run log")
        st.dataframe(runs, hide_index=True)


# ---------------------------------------------------------------------------
ensure_data()
with st.sidebar:
    st.markdown("### Feedback Lens")
    st.caption("Customer feedback intelligence for NordCart, a demo shop")
    st.session_state.setdefault("ask_model", settings.chat_model)
    with st.expander("Developer settings"):
        st.session_state.ask_model = st.selectbox("Model for the Ask agent", list(AVAILABLE_CHAT_MODELS),
                                                  index=list(AVAILABLE_CHAT_MODELS).index(st.session_state.ask_model))
        st.caption(f"API key: {'set' if settings.has_api_key else 'missing'}")

pages = st.navigation([st.Page(page_overview, title="Overview", default=True), st.Page(page_themes, title="Themes"),
                       st.Page(page_explore, title="Explore"), st.Page(page_ask, title="Ask"),
                       st.Page(page_pipeline, title="Pipeline")])
pages.run()
