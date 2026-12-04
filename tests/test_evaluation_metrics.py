import pytest

from src.evaluation.metrics import (
    evaluate_predictions,
)


def test_perfect_classification():

    result = evaluate_predictions(

        [0, 0, 1, 1],

        [0, 0, 1, 1],

        scores=[0.1, 0.2, 0.8, 0.9],
    )

    assert result["f1_score"] == 1.0

    assert result["roc_auc"] == 1.0

    assert result["average_precision"] == 1.0


def test_false_positive_rate():

    result = evaluate_predictions(

        [0, 0, 1, 1],

        [0, 1, 1, 0],
    )

    assert result["false_positive_rate"] == 0.5

    assert result["false_negative_rate"] == 0.5

    assert result["alerts_per_1000"] == 500


def test_brier_score():

    result = evaluate_predictions(

        [0, 1],

        [0, 1],

        probabilities=[0.1, 0.9],
    )

    assert result["brier_score"] == pytest.approx(
        0.01
    )


def test_missing_probability_metrics():

    result = evaluate_predictions(

        [0, 1],

        [0, 1],
    )

    assert result["roc_auc"] is None

    assert result["average_precision"] is None

    assert result["brier_score"] is None


def test_invalid_probabilities():

    with pytest.raises(ValueError):

        evaluate_predictions(

            [0, 1],

            [0, 1],

            probabilities=[0.1, 1.5],
        )


def test_empty_dataset():

    with pytest.raises(ValueError):

        evaluate_predictions([], [])