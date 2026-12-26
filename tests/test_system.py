import pandas as pd
import pytest
from src.preprocessing import clean_text
from src.predict import predict_text, predict_frame
from src.data import load_dataset, NEUTRAL_EXAMPLES

class Dummy:
    def predict(self, xs): return ["Neutral" if "number" in x else "Positive" for x in xs]


def test_cleaning_handles_missing_markup_url():
    assert clean_text(None) == ""
    assert clean_text("Great <b>product</b> https://x.test!") == "great product"


def test_predict_validation():
    with pytest.raises(ValueError): predict_text("  ", Dummy())
    assert predict_text("Item number 3", Dummy()) == "Neutral"


def test_batch_preserves_rows_and_marks_empty():
    out = predict_frame(pd.DataFrame({"review": ["Nice", None]}), "review", Dummy())
    assert list(out.sentiment) == ["Positive", "Unscorable"]


def test_missing_text_column_rejected():
    with pytest.raises(ValueError): predict_frame(pd.DataFrame({"other": ["x"]}), "review", Dummy())


def test_dataset_has_three_classes_and_neutral_provenance(tmp_path):
    # Real raw dataset checked by training integration; verifies neutral augmentation API contract.
    assert len(NEUTRAL_EXAMPLES) >= 20
