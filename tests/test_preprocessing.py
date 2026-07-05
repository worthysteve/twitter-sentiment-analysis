"""Tests for src.preprocessing.clean_tweet_text."""

import numpy as np

from src.preprocessing import clean_tweet_text


def test_normal_text_is_lowercased_and_lemmatized():
    result = clean_tweet_text("I LOVED these Games")
    assert result == "loved game"


def test_urls_are_removed():
    assert "http" not in clean_tweet_text("check this out https://t.co/abc123")
    assert "www" not in clean_tweet_text("see www.example.com now")


def test_negations_are_preserved():
    # 'not' must survive stopword removal - it flips sentiment
    assert "not" in clean_tweet_text("this is not good").split()


def test_numbers_and_punctuation_removed():
    result = clean_tweet_text("scored 100 points!!! amazing...")
    assert "100" not in result
    assert "!" not in result


def test_empty_and_whitespace_input():
    assert clean_tweet_text("") == ""
    assert clean_tweet_text("   ") == ""


def test_none_and_nan_input():
    assert clean_tweet_text(None) == ""
    assert clean_tweet_text(np.nan) == ""


def test_non_string_input_is_coerced():
    assert isinstance(clean_tweet_text(12345), str)


def test_url_only_tweet_becomes_empty():
    assert clean_tweet_text("https://example.com/page") == ""
