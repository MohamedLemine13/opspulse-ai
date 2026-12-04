import pytest
import pandas as pd

from src.evaluation.thresholds import (
    apply_threshold,
    evaluate_thresholds,
    select_threshold,
)


def test_apply_threshold():

    predictions = apply_threshold(

        [0.1, 0.5, 0.8],

        0.5,
    )

    assert predictions.tolist() == [
        0, 1, 1
    ]


def test_threshold_selection():

    results = evaluate_thresholds(

        [0, 0, 0, 1, 1],

        [0.10, 0.20, 0.60, 0.45, 0.90],
    )

    selected = select_threshold(

        results,

        min_recall=0.80,
    )

    assert selected["threshold"] == pytest.approx(
        0.45
    )

    assert selected["recall"] == 1.0


def test_minimum_recall_constraint():

    results = pd.DataFrame([

        {
            "threshold": 0.9,
            "precision": 1.0,
            "recall": 0.5,
            "f1_score": 0.6667,
        },

        {
            "threshold": 0.6,
            "precision": 0.8,
            "recall": 0.9,
            "f1_score": 0.8471,
        },
    ])

    selected = select_threshold(

        results,

        min_recall=0.80,
    )

    assert selected["threshold"] == 0.6


def test_invalid_threshold():

    with pytest.raises(ValueError):

        apply_threshold(

            [0.1, 0.8],

            1.5,
        )


def test_invalid_recall_target():

    with pytest.raises(ValueError):

        select_threshold(

            pd.DataFrame(),

            min_recall=1.5,
        )


def test_no_eligible_threshold():

    results = pd.DataFrame({

        "threshold": [0.9],

        "recall": [0.5],
    })

    with pytest.raises(ValueError):

        select_threshold(

            results,

            min_recall=0.80,
        )