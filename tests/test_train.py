"""Unit tests for src/train.py (binary + category classifiers)."""

import joblib
import pytest

import generate_reviews as gen
import train


def test_evaluate_perfect_predictions(capsys):
    result = train.evaluate("perfect", [1, 0, 1], [1, 0, 1])
    assert result == {"accuracy": 1.0, "f1_weighted": 1.0}
    assert "perfect: accuracy=1.0000" in capsys.readouterr().out


def test_evaluate_half_correct():
    result = train.evaluate("half", [1, 0, 1, 0], [1, 1, 0, 0])
    assert result == {"accuracy": 0.5, "f1_weighted": 0.5}


def test_evaluate_all_wrong():
    result = train.evaluate("wrong", [1, 1, 0, 0], [0, 0, 1, 1])
    assert result["accuracy"] == 0.0
    assert result["f1_weighted"] == 0.0


def test_evaluate_rounds_to_four_places():
    result = train.evaluate("third", [1, 0, 0], [1, 1, 0])
    assert result["accuracy"] == pytest.approx(0.6667)


def test_defect_categories_match_generator():
    assert set(train.DEFECT_CATEGORIES) == set(gen.DEFECT_TEMPLATES)
    assert len(train.DEFECT_CATEGORIES) == 6


def test_split_and_seed_constants():
    assert train.TEST_SIZE == 0.25
    assert train.SEED == 42


def test_main_trains_and_saves_both_models(tmp_path, monkeypatch):
    data_path = tmp_path / "reviews.csv"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    gen.generate(500, seed=42).to_csv(data_path, index=False)
    monkeypatch.setattr(train, "DATA_PATH", data_path)
    monkeypatch.setattr(train, "MODELS_DIR", models_dir)

    metrics = train.main()

    assert set(metrics) == {"binary", "category"}
    for model_metrics in metrics.values():
        assert set(model_metrics) == {"accuracy", "f1_weighted"}
        assert model_metrics["accuracy"] > 0.9
        assert model_metrics["f1_weighted"] > 0.9
    assert sorted(path.name for path in models_dir.iterdir()) == [
        "binary_clf.joblib", "category_clf.joblib", "vectorizer.joblib",
    ]


def test_saved_models_predict_expected_labels(tmp_path, monkeypatch):
    data_path = tmp_path / "reviews.csv"
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    gen.generate(500, seed=42).to_csv(data_path, index=False)
    monkeypatch.setattr(train, "DATA_PATH", data_path)
    monkeypatch.setattr(train, "MODELS_DIR", models_dir)
    train.main()

    vectorizer = joblib.load(models_dir / "vectorizer.joblib")
    binary_clf = joblib.load(models_dir / "binary_clf.joblib")
    category_clf = joblib.load(models_dir / "category_clf.joblib")

    from preprocess import clean_text

    crash = vectorizer.transform(
        [clean_text("The app crashes every time I open the controls")]
    )
    assert binary_clf.predict(crash)[0] == 1
    assert category_clf.predict(crash)[0] in train.DEFECT_CATEGORIES
