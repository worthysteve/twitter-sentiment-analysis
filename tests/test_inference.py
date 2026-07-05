"""Tests for the saved model artifacts via src.inference.

These tests require artifacts/metadata.json and its model pipelines,
produced by notebooks/twitter_sentiment_analysis_production.ipynb. They
are skipped (not failed) when the artifacts haven't been generated yet.
"""

import pytest

from src.inference import METADATA_PATH, list_available_models, load_metadata, load_pipeline, predict_sentiment
from src.utils import CLASS_LABELS

pytestmark = pytest.mark.skipif(
    not METADATA_PATH.exists(),
    reason="Model artifacts not built yet - run the production notebook first",
)


@pytest.fixture(scope="module")
def metadata():
    return load_metadata()


@pytest.fixture(scope="module")
def default_pipeline(metadata):
    return load_pipeline(metadata["default_model"])


def test_metadata_matches_class_labels(metadata):
    assert metadata["class_labels"] == CLASS_LABELS


def test_default_model_is_one_of_the_saved_models(metadata):
    assert metadata["default_model"] in metadata["models"]


def test_every_saved_model_loads_and_predicts(metadata):
    for model_name in list_available_models(metadata):
        pipeline = load_pipeline(model_name, metadata=metadata)
        result = predict_sentiment(pipeline, ["I love this so much!"])[0]
        assert result["sentiment"] in CLASS_LABELS


def test_unknown_model_name_raises(metadata):
    with pytest.raises(ValueError):
        load_pipeline("Not A Real Model", metadata=metadata)


def test_single_prediction_returns_valid_class(default_pipeline):
    result = predict_sentiment(default_pipeline, ["I love this game so much!"])[0]
    assert result["sentiment"] in CLASS_LABELS
    if result["confidence"] is not None:
        assert 0.0 <= result["confidence"] <= 1.0


def test_batch_prediction_alignment(default_pipeline):
    texts = [
        "This is amazing, best day ever!",
        "Server maintenance is scheduled for tomorrow.",
        "Absolutely terrible experience, never again.",
    ]
    results = predict_sentiment(default_pipeline, texts)
    assert len(results) == len(texts)
    assert all(r["sentiment"] in CLASS_LABELS for r in results)


def test_malformed_inputs_do_not_crash(default_pipeline):
    results = predict_sentiment(default_pipeline, ["", "   ", "!!!", "https://only-a-url.com"])
    assert len(results) == 4
    assert all(r["sentiment"] in CLASS_LABELS for r in results)


def test_never_predicts_irrelevant(default_pipeline):
    texts = ["random off topic text about nothing in particular"] * 3
    for r in predict_sentiment(default_pipeline, texts):
        assert r["sentiment"] != "Irrelevant"
