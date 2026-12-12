"""Unit tests for src/generate_reviews.py (synthetic dataset generator)."""

import pandas as pd
import pytest

import generate_reviews as gen


@pytest.fixture(scope="module")
def dataset():
    return gen.generate()


def test_default_shape_and_schema(dataset):
    assert dataset.shape == (1300, 7)
    assert list(dataset.columns) == [
        "review_id", "text", "star_rating", "date",
        "app_version", "is_defect", "category",
    ]


def test_review_ids_are_sequential_and_unique(dataset):
    assert dataset["review_id"].iloc[0] == "R00000"
    assert dataset["review_id"].iloc[-1] == "R01299"
    assert dataset["review_id"].is_unique


def test_seeded_generation_is_deterministic():
    first = gen.generate(50, seed=1)
    second = gen.generate(50, seed=1)
    pd.testing.assert_frame_equal(first, second)


def test_different_seed_changes_output():
    assert not gen.generate(50, seed=1).equals(gen.generate(50, seed=2))


def test_custom_size():
    small = gen.generate(20, seed=7)
    assert len(small) == 20
    assert small["review_id"].tolist()[:3] == ["R00000", "R00001", "R00002"]


def test_defect_share_matches_seeded_dataset(dataset):
    counts = dataset["is_defect"].value_counts().to_dict()
    assert counts == {1: 800, 0: 500}


def test_defect_categories_are_the_six_defect_classes(dataset):
    defects = dataset[dataset["is_defect"] == 1]
    assert set(defects["category"]) == set(gen.DEFECT_TEMPLATES)
    assert set(gen.DEFECT_TEMPLATES) == {
        "crash", "battery_drain", "connectivity",
        "ui_bug", "performance", "login_auth",
    }


def test_non_defect_categories_are_the_three_non_defect_types(dataset):
    non_defects = dataset[dataset["is_defect"] == 0]
    assert set(non_defects["category"]) == set(gen.NON_DEFECT)
    assert set(gen.NON_DEFECT) == {"praise", "feature_request", "question"}


def test_no_unfilled_template_placeholders(dataset):
    assert not dataset["text"].str.contains(r"\{dev\}|\{ver\}").any()
    assert (dataset["text"].str.strip() != "").all()


def test_star_ratings_in_range_and_defects_skew_low(dataset):
    assert dataset["star_rating"].between(1, 5).all()
    means = dataset.groupby("is_defect")["star_rating"].mean()
    assert means[1] < 2.0
    assert means[0] > 4.0


def test_dates_within_configured_window(dataset):
    dates = pd.to_datetime(dataset["date"])
    assert dates.min() >= gen.START_DATE
    assert dates.max() <= gen.END_DATE


def test_app_versions_come_from_release_train(dataset):
    assert set(dataset["app_version"]) == set(gen.VERSIONS)


def test_mixes_and_star_weights_sum_to_one():
    assert sum(gen.CATEGORY_MIX.values()) == pytest.approx(1.0)
    assert sum(gen.NONDEFECT_MIX.values()) == pytest.approx(1.0)
    for weights in (gen.DEFECT_STARS, gen.PRAISE_STARS,
                    gen.FEATURE_STARS, gen.QUESTION_STARS):
        assert len(weights) == 5
        assert sum(weights) == pytest.approx(1.0)


def test_template_pools_are_non_empty():
    for pool in list(gen.DEFECT_TEMPLATES.values()) + list(gen.NON_DEFECT.values()):
        assert len(pool) >= 8
        assert all(isinstance(template, str) and template for template in pool)
