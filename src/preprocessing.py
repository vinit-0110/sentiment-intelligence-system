"""Text normalization; avoids external NLTK corpora downloads."""
import re
import unicodedata
from nltk.stem import SnowballStemmer

_STEMMER = SnowballStemmer("english")
_URL = re.compile(r"https?://\S+|www\.\S+", re.I)
_TAG = re.compile(r"<[^>]+>")
_NONWORD = re.compile(r"[^a-z0-9'\s]")


def clean_text(text: object, *, stem: bool = False) -> str:
    """Normalize one text value. Empty/missing values become empty string."""
    if text is None:
        return ""
    try:
        if isinstance(text, float) and text != text:
            return ""
    except TypeError:
        pass
    value = unicodedata.normalize("NFKC", str(text)).lower()
    value = _TAG.sub(" ", value)
    value = _URL.sub(" ", value)
    value = re.sub(r"\b\d+\b", " number ", value)
    value = _NONWORD.sub(" ", value)
    tokens = re.findall(r"[a-z0-9']+", value)
    if stem:
        tokens = [_STEMMER.stem(token) for token in tokens]
    return " ".join(tokens)
