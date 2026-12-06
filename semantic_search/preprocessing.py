"""Text cleaning and tokenising.

Requirement 4.1: the *same* steps are applied to documents and to queries.
Logic is identical to the notebook (clean_text / tokenize_text).
"""
from __future__ import annotations

import re
from functools import lru_cache

# Negations are kept on purpose: "cannot access" and "can access" must differ.
IMPORTANT_WORDS = frozenset({"no", "not", "nor", "cannot", "without", "never", "neither"})


@lru_cache(maxsize=1)
def get_stop_words() -> frozenset:
    """NLTK English stop-words minus negations (downloaded on first use)."""
    import nltk
    from nltk.corpus import stopwords

    try:
        words = stopwords.words("english")
    except LookupError:
        nltk.download("stopwords", quiet=True)
        try:
            words = stopwords.words("english")
        except LookupError as exc:  # pragma: no cover - offline machines
            raise RuntimeError(
                "NLTK stop-words are missing and could not be downloaded. "
                "Run once with internet access: python -c \"import nltk; nltk.download('stopwords')\""
            ) from exc
    return frozenset(set(words) - IMPORTANT_WORDS)


def clean_text(text: str) -> str:
    """Lowercase, replace special characters with spaces, collapse whitespace."""
    text = str(text).lower()
    text = re.sub(r"[^a-z0-9\s']", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def tokenize_text(text: str) -> list:
    """Split cleaned text into tokens; drop stop-words and 1-character tokens."""
    stop_words = get_stop_words()
    return [w for w in text.split() if w not in stop_words and len(w) > 1]


def preprocess(text: str) -> list:
    """Full pipeline for one raw string (query or document)."""
    return tokenize_text(clean_text(text))
