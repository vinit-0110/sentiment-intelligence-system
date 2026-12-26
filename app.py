"""Streamlit sentiment analysis dashboard."""
from pathlib import Path
import json
import pandas as pd
import streamlit as st
import matplotlib.pyplot as plt
import seaborn as sns
from src.predict import load_model, predict_text, predict_frame
from src.eda import plot_distribution, plot_wordcloud

st.set_page_config(page_title="Sentiment Intelligence System", page_icon="📊", layout="wide")
st.title("Sentiment Intelligence System")
st.caption("CPU-friendly TF-IDF sentiment analysis · Positive / Negative / Neutral")

@st.cache_resource
def model_bundle():
    model = load_model()
    meta_path = Path("models/metadata.json")
    meta = json.loads(meta_path.read_text(encoding="utf-8")) if meta_path.exists() else {}
    return model, meta

try:
    model, metadata = model_bundle()
except (FileNotFoundError, OSError, ValueError) as exc:
    st.error(f"Model unavailable: {exc}"); st.info("From the project root run: python -m src.train"); st.stop()

st.sidebar.header("Navigation")
view = st.sidebar.radio("Choose view", ["Overview", "Single review", "Batch CSV", "Model evaluation"])
if metadata.get("neutral_data_note"):
    st.sidebar.warning(metadata["neutral_data_note"])

if view == "Overview":
    data_path = Path("data/processed/reviews.csv")
    if not data_path.exists(): st.warning("Training data summary is missing; run python -m src.train."); st.stop()
    data = pd.read_csv(data_path)
    counts = data.label.value_counts()
    cols = st.columns(3)
    for col, name in zip(cols, ["Positive", "Neutral", "Negative"]): col.metric(name, int(counts.get(name, 0)))
    st.pyplot(plot_distribution(data))
    cols = st.columns(3)
    for col, name in zip(cols, ["Positive", "Neutral", "Negative"]):
        with col: st.pyplot(plot_wordcloud(data, name))
    st.caption("Dashboard shows training-set distribution, not a live customer population estimate.")
elif view == "Single review":
    review = st.text_area("Customer review", placeholder="Type a review…", max_chars=10000)
    if st.button("Analyze sentiment", type="primary"):
        try:
            st.success(f"Predicted sentiment: {predict_text(review, model)}")
        except ValueError as exc: st.error(str(exc))
elif view == "Batch CSV":
    upload = st.file_uploader("Upload CSV", type=["csv"])
    if upload:
        try:
            frame = pd.read_csv(upload)
            if frame.empty: raise ValueError("CSV has no rows.")
            text_col = st.selectbox("Text column", frame.columns)
            if st.button("Predict batch", type="primary"):
                result = predict_frame(frame, text_col, model)
                st.dataframe(result, use_container_width=True)
                st.download_button("Download predictions", result.to_csv(index=False).encode("utf-8"), "sentiment_predictions.csv", "text/csv")
                st.bar_chart(result.sentiment.value_counts())
        except (ValueError, pd.errors.ParserError, UnicodeDecodeError) as exc: st.error(f"Could not process CSV: {exc}")
elif view == "Model evaluation":
    path = Path("reports/model_comparison.csv")
    if not path.exists(): st.warning("Evaluation report not found; run python -m src.train."); st.stop()
    metrics = pd.read_csv(path)
    st.subheader("Held-out model comparison")
    st.dataframe(metrics.style.format({c: "{:.3f}" for c in metrics.columns if c != "model"}), use_container_width=True)
    st.bar_chart(metrics.set_index("model")[["accuracy", "precision_macro", "recall_macro", "f1_macro"]])
    cm_path = Path("reports/confusion_matrix.csv")
    if cm_path.exists():
        cm = pd.read_csv(cm_path, index_col=0)
        fig, ax = plt.subplots(figsize=(5, 4)); sns.heatmap(cm, annot=True, fmt="d", cmap="Blues", ax=ax); ax.set(xlabel="Predicted", ylabel="Actual", title="Best model confusion matrix"); st.pyplot(fig)
    st.caption(f"Best model: {metadata.get('best_model', 'unknown')} · fixed random seed: {metadata.get('seed', 42)}")
