import numpy as np
import pandas as pd
import pytest

from src.evaluation.tuning import (
    split_fit_calibration,
    tune_models,
)


@pytest.fixture
def dataset():

    size = 100

    return pd.DataFrame({

        "event_id": [

            f"EVT-{i}"

            for i in range(size)
        ],

        "timestamp": pd.date_range(

            "2026-01-01",

            periods=size,

            freq="5min",

            tz="UTC",
        ),

        "cpu_pct": np.tile(
            [30.0, 95.0], 50
        ),

        "memory_pct": np.tile(
            [50.0, 90.0], 50
        ),

        "error_rate": np.tile(
            [0.01, 0.30], 50
        ),

        "p95_latency_ms": np.tile(
            [200.0, 2500.0], 50
        ),

        "incident_label": np.tile(
            [0, 1], 50
        ),
    })


def test_calibration_split(dataset):

    fit, calibration = split_fit_calibration(

        dataset,

        calibration_size=20,
    )

    assert len(fit) == 80

    assert len(calibration) == 20

    assert (

        fit["timestamp"].max()

        < calibration["timestamp"].min()
    )


def test_no_overlap(dataset):

    fit, calibration = split_fit_calibration(

        dataset,

        calibration_size=20,
    )

    assert set(

        fit["event_id"]

    ).isdisjoint(

        calibration["event_id"]
    )


def test_invalid_calibration_size(dataset):

    with pytest.raises(ValueError):

        split_fit_calibration(

            dataset,

            calibration_size=100,
        )


def test_hyperparameter_search(dataset):

    grids = {

        "logistic_regression": {

            "classifier__C": [
                0.1, 1.0
            ],
        },
    }

    models, results = tune_models(

        dataset,

        n_splits=2,

        parameter_grids=grids,

        n_jobs=1,
    )

    assert "logistic_regression" in models

    assert len(results) == 2

    assert results["mean_test_score"].between(

        0, 1

    ).all()