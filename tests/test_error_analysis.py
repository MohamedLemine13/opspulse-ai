import pandas as pd
import pytest

from src.evaluation.error_analysis import (

    build_error_frame,

    summarize_errors,
)


@pytest.fixture
def dataset():

    return pd.DataFrame({

        "incident_label": [
            0, 0, 1, 1
        ],

        "service": [
            "api", "api",
            "database", "database",
        ],

        "timestamp": pd.date_range(

            "2026-01-01",

            periods=4,

            freq="h",

            tz="UTC",
        ),
    })


def test_error_types(dataset):

    errors = build_error_frame(

        dataset,

        [0, 1, 0, 1],
    )

    assert errors["error_type"].tolist() == [

        "TN", "FP", "FN", "TP"
    ]


def test_grouped_errors(dataset):

    errors = build_error_frame(

        dataset,

        [0, 1, 0, 1],
    )

    result = summarize_errors(

        errors,

        "service",
    )

    assert result["fp"].sum() == 1

    assert result["fn"].sum() == 1

    assert result["total_events"].sum() == 4


def test_prediction_length(dataset):

    with pytest.raises(ValueError):

        build_error_frame(

            dataset,

            [0, 1],
        )