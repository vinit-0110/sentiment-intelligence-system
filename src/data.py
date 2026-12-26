"""Dataset ingestion, validation, and augmentation with transparent neutral examples."""
from pathlib import Path
import zipfile
import urllib.request
import pandas as pd

DATA_URL = "https://archive.ics.uci.edu/static/public/331/sentiment+labelled+sentences.zip"
NEUTRAL_EXAMPLES = [
    "The package arrived on Tuesday.", "The meeting started at 10 am.",
    "I received the order this morning.", "The product is available in three colors.",
    "The delivery took four days.", "The item matches the product description.",
    "I contacted support about my account.", "The box contains two cables.",
    "The store is located near the station.", "The subscription renews next month.",
    "My order number is listed on the receipt.", "The device has a six inch display.",
    "The instructions are included in the box.", "This model was released last year.",
    "The service is available on weekdays.", "I used the product for two weeks.",
    "The screen measures twelve inches.", "The return window is thirty days.",
    "There are four items in the package.", "The appointment is scheduled for Friday.",
    "It comes with a charging cable.", "The invoice was sent by email.",
    "The store opens at nine o'clock.", "My account was created in March.",
    "The product weighs about one kilogram.", "The order contains a blue shirt.",
    "The warranty lasts for one year.", "The app supports Android and iOS.",
    "The table is made of wood.", "The delivery address is on file.",
]


def download_dataset(raw_dir: Path) -> None:
    raw_dir.mkdir(parents=True, exist_ok=True)
    zip_path = raw_dir / "uci_sentiment.zip"
    if not zip_path.exists():
        urllib.request.urlretrieve(DATA_URL, zip_path)
    with zipfile.ZipFile(zip_path) as archive:
        archive.extractall(raw_dir)


def load_dataset(raw_dir: Path, include_neutral: bool = True) -> pd.DataFrame:
    """Load UCI files, validate, deduplicate, and append documented neutral examples."""
    folder = raw_dir / "sentiment labelled sentences"
    paths = sorted(folder.glob("*_labelled.txt"))
    if not paths:
        download_dataset(raw_dir)
        paths = sorted((raw_dir / "sentiment labelled sentences").glob("*_labelled.txt"))
    frames = []
    for path in paths:
        frame = pd.read_csv(path, sep="\t", names=["text", "label"], header=None, quoting=3, on_bad_lines="skip")
        frame["source"] = f"UCI:{path.stem}"
        frames.append(frame)
    if not frames:
        raise FileNotFoundError(f"No UCI *_labelled.txt files found under {raw_dir}")
    data = pd.concat(frames, ignore_index=True)
    data["text"] = data["text"].fillna("").astype(str).str.strip()
    data["label"] = pd.to_numeric(data["label"], errors="coerce")
    data = data.dropna(subset=["label"]).copy()
    data = data[data["label"].isin([0, 1]) & data["text"].ne("")]
    data["label"] = data["label"].map({0: "Negative", 1: "Positive"})
    data = data.drop_duplicates(subset=["text"], keep="first")
    data["source"] = data["source"].astype(str)
    if include_neutral:
        neutral = pd.DataFrame({"text": NEUTRAL_EXAMPLES, "label": "Neutral", "source": "curated-neutral"})
        data = pd.concat([data, neutral], ignore_index=True).drop_duplicates(subset=["text"], keep="first")
    data = data.reset_index(drop=True)
    if data.empty or data["label"].nunique() < 2:
        raise ValueError("Dataset must contain non-empty text and at least two valid sentiment classes.")
    return data


def validate_prediction_frame(frame: pd.DataFrame, text_column: str) -> pd.DataFrame:
    if text_column not in frame.columns:
        raise ValueError(f"CSV must contain a '{text_column}' column. Found: {', '.join(map(str, frame.columns))}")
    result = frame.copy()
    result[text_column] = result[text_column].fillna("").astype(str)
    if len(result) == 0:
        raise ValueError("CSV has no rows.")
    return result
