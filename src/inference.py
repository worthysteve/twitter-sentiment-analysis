"""Load a saved model pipeline and run predictions.

Each artifact saved by the notebook is a complete scikit-learn Pipeline
(TF-IDF vectorizer + classifier). Callers only need to supply raw tweet
text - this module cleans it with :mod:`src.preprocessing` before handing
it to the pipeline, so the notebook and the app never fall out of sync.
"""

from __future__ import annotations

import json
from pathlib import Path

import joblib

from src.preprocessing import clean_tweet_text

CLASS_LABELS = ["Negative", "Neutral", "Positive"]

PROJECT_ROOT = Path(__file__).resolve().parent.parent
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"
METADATA_PATH = ARTIFACTS_DIR / "metadata.json"


def load_metadata(path: Path = METADATA_PATH) -> dict:
    """Load the metadata saved alongside the model pipelines (model list,
    default model, validated metrics)."""
    if not Path(path).exists():
        raise FileNotFoundError(
            f"Model metadata not found at {path}. "
            "Run notebooks/twitter_sentiment_analysis_production.ipynb "
            "to train and save the models."
        )
    with open(path) as f:
        return json.load(f)


def list_available_models(metadata: dict | None = None) -> list[str]:
    """Names of the models that have a saved pipeline, in the order they
    were trained."""
    metadata = metadata or load_metadata()
    return list(metadata["models"].keys())


def load_pipeline(model_name: str | None = None, metadata: dict | None = None):
    """Load a saved model pipeline by name.

    Parameters
    ----------
    model_name:
        One of the names returned by :func:`list_available_models`.
        Defaults to the metadata's ``default_model`` (the best-performing
        model) when not given.
    metadata:
        Pass in an already-loaded metadata dict to avoid reading the file
        twice.

    Raises
    ------
    FileNotFoundError
        If the artifact hasn't been generated yet.
    ValueError
        If ``model_name`` isn't one of the saved models.
    """
    metadata = metadata or load_metadata()
    if model_name is None:
        model_name = metadata["default_model"]
    if model_name not in metadata["models"]:
        raise ValueError(
            f"Unknown model '{model_name}'. Available models: "
            f"{list(metadata['models'])}"
        )

    path = ARTIFACTS_DIR / metadata["models"][model_name]["file"]
    if not path.exists():
        raise FileNotFoundError(
            f"Model artifact not found at {path}. Run the notebook to "
            "regenerate it."
        )
    return joblib.load(path)


def predict_sentiment(pipeline, texts: list[str]) -> list[dict]:
    """Predict sentiment for a list of raw tweet texts.

    Parameters
    ----------
    pipeline:
        The fitted scikit-learn Pipeline returned by :func:`load_pipeline`.
    texts:
        Raw (uncleaned) tweet strings.

    Returns
    -------
    list of dict
        One dict per input with keys ``sentiment`` (Negative / Neutral /
        Positive) and ``confidence`` (float probability, or None when the
        underlying classifier doesn't expose predict_proba).
    """
    cleaned = [clean_tweet_text(t) for t in texts]
    predictions = pipeline.predict(cleaned)

    confidences: list[float | None]
    if hasattr(pipeline, "predict_proba"):
        probas = pipeline.predict_proba(cleaned)
        confidences = [float(row.max()) for row in probas]
    else:
        confidences = [None] * len(texts)

    return [
        {"sentiment": str(label), "confidence": conf}
        for label, conf in zip(predictions, confidences)
    ]
