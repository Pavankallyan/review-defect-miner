"""Unit tests for src/topics.py (LDA topic modeling over defect reviews)."""

import json

import pytest

import generate_reviews as gen
import topics
from preprocess import STOPWORDS


@pytest.fixture(scope="module")
def reviews_csv(tmp_path_factory):
    path = tmp_path_factory.mktemp("topics") / "reviews.csv"
    gen.generate().to_csv(path, index=False)
    return path


def test_topic_constants():
    assert topics.N_TOPICS == 6
    assert topics.N_TOP_WORDS == 10
    assert topics.SEED == 42


def test_topic_stopwords_extend_preprocess_stopwords():
    assert STOPWORDS <= topics.TOPIC_STOPWORDS
    # Device/product filler is removed so topics surface defect language.
    for word in ("thermostat", "doorbell", "camera", "device", "nestmate"):
        assert word in topics.TOPIC_STOPWORDS


def test_fit_topics_returns_requested_number_of_topics(reviews_csv, monkeypatch):
    monkeypatch.setattr(topics, "DATA_PATH", reviews_csv)
    result = topics.fit_topics(n_topics=3)
    assert list(result) == ["topic_0", "topic_1", "topic_2"]
    for words in result.values():
        assert len(words) == topics.N_TOP_WORDS
        assert all(isinstance(word, str) and word for word in words)


def test_fit_topics_excludes_stopwords(reviews_csv, monkeypatch):
    monkeypatch.setattr(topics, "DATA_PATH", reviews_csv)
    result = topics.fit_topics(n_topics=3)
    for words in result.values():
        assert not (set(words) & topics.TOPIC_STOPWORDS)


def test_fit_topics_is_deterministic_for_a_seed(reviews_csv, monkeypatch):
    monkeypatch.setattr(topics, "DATA_PATH", reviews_csv)
    assert topics.fit_topics(n_topics=3, seed=42) == topics.fit_topics(
        n_topics=3, seed=42
    )


def test_main_writes_topics_json(reviews_csv, tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(topics, "DATA_PATH", reviews_csv)
    monkeypatch.setattr(topics, "MODELS_DIR", tmp_path)

    result = topics.main()

    saved = json.loads((tmp_path / "topics.json").read_text())
    assert saved == result
    assert list(saved) == [f"topic_{i}" for i in range(topics.N_TOPICS)]
    assert "Saved topics to" in capsys.readouterr().out
