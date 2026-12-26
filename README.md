# Sentiment Intelligence System

A modular, CPU-compatible review classifier and Streamlit dashboard for Positive, Negative and Neutral sentiment. Python 3.10–3.12 is recommended; tested under Python 3.12. Models use TF-IDF word unigrams/bigrams and Logistic Regression, Multinomial Naive Bayes and Linear SVM.

## Data and limitations

The project downloads the UCI Sentiment Labelled Sentences dataset (3,000 review sentences from Amazon, IMDb and Yelp; 1,000 each positive and negative). It is CC BY 4.0. Citation: Kotzias, D. (2015), UCI Machine Learning Repository, DOI: https://doi.org/10.24432/C57604. **UCI has no neutral examples.** To provide the requested three-class functionality, the pipeline appends 30 short, explicitly curated neutral statements. These are not customer reviews; performance on Neutral should not be treated as representative or production-grade. Obtain and validate a domain-specific neutral corpus before deployment for business decisions.

## Setup (Windows 11 PowerShell)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -r requirements.txt
```

If PowerShell blocks activation, use `Set-ExecutionPolicy -Scope Process Bypass` for that session, or call `\.venv\Scripts\python.exe` directly.

## Acquire data, train and evaluate

```powershell
python -m src.train
```

Training downloads the UCI archive into `data/raw/` if absent, validates labels, drops blank/malformed rows and duplicate texts, then makes a stratified 80/20 train/test split (seed 42). TF-IDF is fit within each estimator pipeline on training text only, avoiding vocabulary leakage. The best model is selected by held-out macro F1. Artifacts: `models/sentiment_pipeline.joblib`, `models/metadata.json`, `data/processed/reviews.csv`, and metrics/confusion matrix/classification report under `reports/`.

## Test and run

```powershell
python -m pytest -q
streamlit run app.py
```

Open the local URL printed by Streamlit. The app supports one-review inference, CSV batch inference and CSV download, dataset sentiment distribution, word clouds, model metrics and confusion matrix. Batch CSV requires a text column; empty cell values return `Unscorable` rather than crashing.

## Project layout

```text
src/        ingestion, validation, preprocessing, training, prediction, EDA
 data/raw/  official UCI download and extracted files
 data/processed/ cleaned combined training data
models/     serialized best pipeline and metadata
reports/    model comparison, confusion matrix, classification report
tests/      automated validation and prediction tests
app.py      Streamlit interface
```

## Production notes

The bundled dataset is small and benchmark-oriented, not a representative production sample. Validate class-specific performance on a held-out, domain-matched and appropriately licensed dataset. Review misclassifications, monitor drift, document retraining, and protect uploaded customer data. Joblib files should only be loaded from trusted sources.
