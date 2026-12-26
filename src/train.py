"""Train and compare leakage-safe TF-IDF text classifiers."""
from pathlib import Path
import json
import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.naive_bayes import MultinomialNB
from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix, classification_report
from src.data import load_dataset
from src.preprocessing import clean_text

SEED = 42


def train(data_dir=Path("data/raw"), model_dir=Path("models"), report_dir=Path("reports")):
    data = load_dataset(Path(data_dir))
    data["clean_text"] = data["text"].map(clean_text)
    data = data[data["clean_text"].str.len() > 0].copy()
    X_train, X_test, y_train, y_test = train_test_split(
        data["clean_text"], data["label"], test_size=0.2, random_state=SEED, stratify=data["label"]
    )
    specs = {
        "Logistic Regression": LogisticRegression(max_iter=2000, class_weight="balanced", random_state=SEED),
        "Multinomial Naive Bayes": MultinomialNB(alpha=0.5),
        "Linear SVM": LinearSVC(class_weight="balanced", random_state=SEED),
    }
    rows, fitted = [], {}
    labels = sorted(data["label"].unique())
    for name, estimator in specs.items():
        pipe = Pipeline([("tfidf", TfidfVectorizer(ngram_range=(1, 2), min_df=2, max_features=30000, sublinear_tf=True)), ("classifier", estimator)])
        pipe.fit(X_train, y_train)
        pred = pipe.predict(X_test)
        p, r, f, _ = precision_recall_fscore_support(y_test, pred, average="macro", zero_division=0)
        rows.append({"model": name, "accuracy": accuracy_score(y_test, pred), "precision_macro": p, "recall_macro": r, "f1_macro": f})
        fitted[name] = (pipe, pred)
    metrics = pd.DataFrame(rows).sort_values("f1_macro", ascending=False).reset_index(drop=True)
    best_name = str(metrics.iloc[0]["model"])
    best_pipe, best_pred = fitted[best_name]
    model_dir, report_dir = Path(model_dir), Path(report_dir)
    model_dir.mkdir(parents=True, exist_ok=True); report_dir.mkdir(parents=True, exist_ok=True)
    joblib.dump(best_pipe, model_dir / "sentiment_pipeline.joblib")
    metrics.to_csv(report_dir / "model_comparison.csv", index=False)
    pd.DataFrame(confusion_matrix(y_test, best_pred, labels=labels), index=labels, columns=labels).to_csv(report_dir / "confusion_matrix.csv")
    (report_dir / "classification_report.txt").write_text(classification_report(y_test, best_pred, labels=labels, zero_division=0), encoding="utf-8")
    metadata = {"best_model": best_name, "seed": SEED, "train_rows": int(len(X_train)), "test_rows": int(len(X_test)), "classes": labels,
                "dataset": "UCI Sentiment Labelled Sentences (binary) + 30 explicitly curated neutral examples",
                "neutral_data_note": "UCI source has only positive and negative examples. Neutral examples are small, manually curated neutral statements; metrics are not a benchmark for production customer reviews."}
    (model_dir / "metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    data.to_csv(Path(data_dir).parent / "processed" / "reviews.csv", index=False)
    return metrics, metadata

if __name__ == "__main__":
    result, meta = train()
    print(result.to_string(index=False)); print("Best model:", meta["best_model"])
