import pandas as pd

from src.ml.dataset import validate_features

from src.evaluation.stress_data import (
    generate_stress_dataset,
)


def test_dataset_size():

    df = generate_stress_dataset()

    assert len(df) == 1000


def test_class_distribution():

    df = generate_stress_dataset()

    assert (

        df["incident_label"] == 0

    ).sum() == 700

    assert (

        df["incident_label"] == 1

    ).sum() == 300


def test_feature_validity():

    df = generate_stress_dataset()

    X = validate_features(df)

    assert X.shape == (1000, 4)


def test_unique_ids():

    df = generate_stress_dataset()

    assert df["event_id"].is_unique

    assert df["timestamp"].is_monotonic_increasing


def test_reproducibility():

    pd.testing.assert_frame_equal(

        generate_stress_dataset(seed=2027),

        generate_stress_dataset(seed=2027),
    )