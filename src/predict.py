"""Prediction API with input validation."""
from pathlib import Path
import joblib
import pandas as pd
from src.preprocessing import clean_text


def load_model(path=Path("models/sentiment_pipeline.joblib")):
    if not Path(path).exists():
        raise FileNotFoundError(f"Trained model not found: {path}. Run python -m src.train first.")
    return joblib.load(path)


def predict_text(text: str, model=None):
    if not isinstance(text, str) or not text.strip():
        raise ValueError("Review text must not be empty.")
    model = model or load_model()
    cleaned = clean_text(text)
    if not cleaned:
        raise ValueError("Review has no usable text after cleaning.")
    return str(model.predict([cleaned])[0])


def predict_frame(frame: pd.DataFrame, text_column: str, model=None) -> pd.DataFrame:
    if text_column not in frame.columns:
        raise ValueError(f"CSV must contain a '{text_column}' column.")
    if frame.empty:
        raise ValueError("CSV has no rows.")
    result = frame.copy()
    model = model or load_model()
    texts = result[text_column].fillna("").astype(str)
    cleaned = texts.map(clean_text)
    result["sentiment"] = [str(model.predict([t])[0]) if t else "Unscorable" for t in cleaned]
    if hasattr(model, "predict_proba"):
        probs = model.predict_proba(cleaned.replace("", " ").tolist())
        result["confidence"] = probs.max(axis=1).round(4)
    return result
