"""Comparative Sentiment Analysis of Twitter Data - Streamlit app.

Serves the model pipelines trained in
notebooks/twitter_sentiment_analysis_production.ipynb. Predicts three
classes only: Negative, Neutral, Positive.
"""

from __future__ import annotations

import io
import json

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

from src.inference import ARTIFACTS_DIR, list_available_models, load_metadata, load_pipeline, predict_sentiment
from src.utils import CLASS_LABELS

MAX_BATCH_ROWS = 5000
MAX_TEXT_CHARS = 10_000

CHARTS_DIR = ARTIFACTS_DIR / "charts"
EDA_SUMMARY_PATH = ARTIFACTS_DIR / "eda" / "eda_summary.json"

SENTIMENT_BADGES = {
    "Negative": ("Negative 👎", "error"),
    "Neutral": ("Neutral ➖", "info"),
    "Positive": ("Positive 👍", "success"),
}

EXAMPLE_TWEETS = {
    "Positive example": "I absolutely love this game, best purchase I've made all year!",
    "Neutral example": "Amazon reported its quarterly earnings this morning.",
    "Negative example": "This update completely ruined the game, nothing works anymore.",
}

st.set_page_config(page_title="Twitter Sentiment Analysis", page_icon="🐦", layout="centered")


@st.cache_resource
def get_metadata() -> dict:
    return load_metadata()


@st.cache_resource
def get_eda_summary() -> dict | None:
    if not EDA_SUMMARY_PATH.exists():
        return None
    with open(EDA_SUMMARY_PATH) as f:
        return json.load(f)


def show_chart(file_name: str, caption: str | None = None) -> None:
    path = CHARTS_DIR / file_name
    if path.exists():
        st.image(str(path), caption=caption, width="stretch")
    else:
        st.info(f"Chart not found: {file_name}. Run the notebook to generate it.")


@st.cache_resource(show_spinner="Loading model...")
def get_model(model_name: str):
    return load_pipeline(model_name)


def show_prediction(result: dict, model_name: str) -> None:
    label, kind = SENTIMENT_BADGES.get(result["sentiment"], (result["sentiment"], "info"))
    message = f"**Predicted sentiment: {label}**"
    if result["confidence"] is not None:
        message += f"\n\nModel confidence: {result['confidence']:.1%}"
    getattr(st, kind)(message)
    st.caption(f"Model: {model_name}")


st.title("Comparative Sentiment Analysis of Twitter Data")
st.caption(
    "Trained on Kaggle's Twitter Entity Sentiment Analysis dataset. "
    "Classifies text as **Negative**, **Neutral** or **Positive**."
)

# ---------------------------------------------------------------- model load
try:
    metadata = get_metadata()
    available_models = list_available_models(metadata)
    default_model = metadata["default_model"]
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

with st.sidebar:
    st.header("Model")
    selected_model = st.selectbox(
        "Choose the model used for prediction",
        available_models,
        index=available_models.index(default_model),
    )
    if selected_model == default_model:
        st.caption("Best performing model on the held-out test set (default).")
    metrics = metadata["models"][selected_model]["metrics"]
    st.metric("Accuracy", f"{metrics['Accuracy']:.1%}")
    st.metric("Macro F1", f"{metrics['Macro F1']:.3f}")

try:
    model = get_model(selected_model)
except FileNotFoundError as exc:
    st.error(str(exc))
    st.stop()

tab_single, tab_batch, tab_insights, tab_about = st.tabs(
    ["Analyze a tweet", "Batch CSV", "Data & NLP Insights", "About & performance"]
)

# ------------------------------------------------------------- single input
with tab_single:
    example_choice = st.selectbox(
        "Try an example (predictions are made live, results are not guaranteed):",
        ["(write your own)"] + list(EXAMPLE_TWEETS),
    )
    default_text = EXAMPLE_TWEETS.get(example_choice, "")

    text = st.text_area(
        "Tweet text",
        value=default_text,
        height=120,
        max_chars=MAX_TEXT_CHARS,
        placeholder="e.g. Just finished the new Borderlands DLC and it was fantastic!",
    )

    if st.button("Analyze Sentiment", type="primary"):
        if not text or not text.strip():
            st.warning("Please enter some text — the input is empty or only whitespace.")
        else:
            try:
                result = predict_sentiment(model, [text.strip()])[0]
                show_prediction(result, selected_model)
            except Exception:
                st.error("Prediction failed unexpectedly. Please try different text.")

# --------------------------------------------------------------- batch mode
with tab_batch:
    st.write(
        f"Upload a CSV, choose the column containing tweet text, and download "
        f"the predictions. Up to {MAX_BATCH_ROWS:,} rows are processed."
    )
    uploaded = st.file_uploader("CSV file", type=["csv"])

    if uploaded is not None:
        try:
            batch_df = pd.read_csv(uploaded)
        except Exception:
            st.error("This file could not be parsed as CSV. Check the format and try again.")
            batch_df = None

        if batch_df is not None and batch_df.empty:
            st.warning("The uploaded CSV contains no rows.")
        elif batch_df is not None:
            text_columns = [c for c in batch_df.columns if batch_df[c].dtype == object]
            if not text_columns:
                st.error("No text columns were found in this CSV.")
            else:
                text_col = st.selectbox("Column containing the text to analyze", text_columns)
                n_missing = batch_df[text_col].isna().sum()
                if n_missing:
                    st.info(f"{n_missing:,} rows have missing text and will be skipped.")

                if len(batch_df) > MAX_BATCH_ROWS:
                    st.warning(f"Only the first {MAX_BATCH_ROWS:,} of "
                               f"{len(batch_df):,} rows will be processed.")
                    batch_df = batch_df.head(MAX_BATCH_ROWS)

                if st.button("Run batch prediction", type="primary"):
                    work = batch_df[batch_df[text_col].notna()].copy()
                    work = work[work[text_col].astype(str).str.strip() != ""]
                    if work.empty:
                        st.warning("No rows with usable text were found.")
                    else:
                        try:
                            with st.spinner(f"Predicting {len(work):,} rows..."):
                                results = predict_sentiment(model, work[text_col].astype(str).tolist())
                            work["predicted_sentiment"] = [r["sentiment"] for r in results]
                            if results and results[0]["confidence"] is not None:
                                work["confidence"] = [r["confidence"] for r in results]

                            st.success(f"Done — {len(work):,} rows predicted using {selected_model}.")
                            st.dataframe(work.head(50), width="stretch")
                            st.bar_chart(work["predicted_sentiment"].value_counts()
                                         .reindex(CLASS_LABELS).fillna(0))

                            buffer = io.StringIO()
                            work.to_csv(buffer, index=False)
                            st.download_button(
                                "Download predictions as CSV",
                                buffer.getvalue(),
                                file_name="sentiment_predictions.csv",
                                mime="text/csv",
                            )
                        except Exception:
                            st.error("Batch prediction failed unexpectedly. "
                                     "Check that the selected column contains plain text.")

# ----------------------------------------------------------------- insights
with tab_insights:
    eda = get_eda_summary()
    if eda is None:
        st.info("No EDA artifacts found yet. Run the notebook to generate the charts and tables shown here.")
    else:
        st.subheader("Class Distribution")
        col1, col2 = st.columns(2)
        with col1:
            show_chart("original_class_distribution.png", "Original 4-class distribution")
        with col2:
            show_chart("final_class_distribution.png", "Final 3-class distribution")

        st.subheader("Entities and Tweet Length")
        col1, col2 = st.columns(2)
        with col1:
            show_chart("entity_distribution.png", "Top 10 entities")
        with col2:
            show_chart("tweet_length_by_sentiment.png", "Word count by sentiment")

        st.subheader("Part-of-Speech Tagging")
        show_chart("pos_tag_frequency.png", "Most common words by part-of-speech tag (sample of 3,000 tweets)")
        st.caption("Top word / tag combinations")
        st.dataframe(pd.DataFrame(eda["pos_counts"]), width="stretch", hide_index=True)

        st.subheader("Named Entity Recognition")
        col1, col2 = st.columns([3, 2])
        with col1:
            show_chart("ner_entity_type_frequency.png", "Most common named entities")
        with col2:
            st.caption("Top named entities")
            st.dataframe(pd.DataFrame(eda["top_entities"]), width="stretch", hide_index=True)

        st.caption("Example tweets with entities highlighted")
        for example in eda["ner_examples"]:
            components.html(example["html"], height=90, scrolling=True)

        st.subheader("Bag of Words and N-Grams")
        show_chart("bag_of_words_top20.png", "Top 20 words by raw frequency")
        col1, col2 = st.columns(2)
        with col1:
            show_chart("bigrams_top15.png", "Top 15 bigrams")
        with col2:
            show_chart("trigrams_top15.png", "Top 15 trigrams")

        st.subheader("Topic Modelling")
        for topic in eda["topics"]:
            st.markdown(f"- {topic}")

        st.subheader("Model Comparison")
        show_chart("model_comparison_macro_f1.png", "Macro F1 by model (same test set)")

        st.subheader("Confusion Matrices")
        cm_cols = st.columns(len(available_models))
        for col, name in zip(cm_cols, available_models):
            with col:
                file_name = "confusion_matrix_" + name.lower().replace(" ", "_") + ".png"
                show_chart(file_name, name)

# -------------------------------------------------------------------- about
with tab_about:
    st.subheader("About this project")
    st.markdown(
        """
This app serves three TF-IDF based sentiment classifiers - Logistic Regression,
SVM, and Random Forest - trained on the Kaggle
[Twitter Entity Sentiment Analysis](https://www.kaggle.com/datasets/jp797498e/twitter-entity-sentiment-analysis)
dataset, alongside a notebook that also benchmarks TextBlob, VADER, and
BERTweet for comparison. Use the sidebar to switch between the trained models.

**Dataset in one line:** `TweetID` (record id), `entity` (topic/brand the
tweet was collected for — used in EDA only), `sentiment` (the label) and
`content` (the tweet text, the model's only input).

The source data has four labels; the **`Irrelevant` class was removed by
design** so the project is a pure three-class polarity task (Negative /
Neutral / Positive). This app never predicts "Irrelevant" — off-topic text
will still receive one of the three polarity labels, which is a known
limitation.

**Other limitations:** sarcasm and irony are not modelled; sentiment models
classify surface language and do not understand human emotion.
        """
    )

    with st.expander("Model details and validated performance"):
        st.markdown(f"**Target classes:** {', '.join(metadata['class_labels'])}")
        st.markdown(f"**Test set size:** {metadata['test_set_size']:,} tweets")
        model_table = pd.DataFrame(
            {name: info["metrics"] for name, info in metadata["models"].items()}
        ).T
        st.table(model_table)

    comparison = metadata.get("comparison")
    if comparison:
        with st.expander("Full comparison (all methods, same test set)"):
            st.dataframe(pd.DataFrame(comparison), width="stretch", hide_index=True)
