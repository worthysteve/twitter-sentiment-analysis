"""Text preprocessing for the TF-IDF based sentiment models.

Cleaning steps: lowercase, remove URLs, remove numbers, remove
punctuation, tokenize, remove stopwords, lemmatize, join back into a
string. Negation words (not, no, nor, never) are kept out of the
stopword list on purpose - dropping them flips the meaning of phrases
like "not good".

This module is shared by the training notebook and the Streamlit app so
inference never drifts from training preprocessing.
"""

from __future__ import annotations

import re

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
NUMBER_PATTERN = re.compile(r"\d+")
PUNCT_PATTERN = re.compile(r"[^\w\s]")

NEGATION_WORDS = {"not", "no", "nor", "never"}

_stopwords: set[str] | None = None
_lemmatizer: WordNetLemmatizer | None = None


def ensure_nltk_resources() -> None:
    """Download required NLTK resources only if they are missing."""
    for resource, path in [
        ("stopwords", "corpora/stopwords"),
        ("wordnet", "corpora/wordnet"),
        ("punkt_tab", "tokenizers/punkt_tab"),
    ]:
        try:
            nltk.data.find(path)
        except LookupError:
            nltk.download(resource, quiet=True)


def _get_stopwords() -> set[str]:
    global _stopwords
    if _stopwords is None:
        ensure_nltk_resources()
        _stopwords = set(stopwords.words("english")) - NEGATION_WORDS
    return _stopwords


def _get_lemmatizer() -> WordNetLemmatizer:
    global _lemmatizer
    if _lemmatizer is None:
        ensure_nltk_resources()
        _lemmatizer = WordNetLemmatizer()
    return _lemmatizer


def clean_tweet_text(text: object) -> str:
    """Clean one tweet for TF-IDF feature extraction.

    Parameters
    ----------
    text:
        The raw tweet. Non-string input is coerced to a string;
        None/NaN become the empty string.

    Returns
    -------
    str
        The cleaned text. May be empty if the tweet contained only a
        URL, numbers or punctuation.
    """
    if text is None or (isinstance(text, float) and text != text):  # NaN check
        return ""
    text = str(text).lower()
    text = URL_PATTERN.sub("", text)
    text = NUMBER_PATTERN.sub("", text)
    text = PUNCT_PATTERN.sub("", text)

    stop = _get_stopwords()
    lemmatizer = _get_lemmatizer()
    tokens = [
        lemmatizer.lemmatize(token)
        for token in word_tokenize(text)
        if token not in stop
    ]
    return " ".join(tokens)
