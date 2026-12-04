import numpy as np
import pandas as pd
import pytest

from sklearn.linear_model import (
    LogisticRegression,
)

from src.evaluation.calibration import (

    probability_logits,

    fit_calibrator,

    raw_probabilities,

    calibrated_probabilities,

    compare_calibration,
)


@pytest.fixture
def trained_model():

    X_train = pd.DataFrame({

        "feature": [
            0, 1, 2, 3,
            7, 8, 9, 10,
        ]
    })

    y_train = [
        0, 0, 0, 0,
        1, 1, 1, 1,
    ]

    model = LogisticRegression()

    model.fit(X_train, y_train)

    X_cal = pd.DataFrame({

        "feature": [
            1.5, 2.5, 7.5, 8.5
        ]
    })

    y_cal = [0, 0, 1, 1]

    return model, X_cal, y_cal


def test_probability_logits():

    result = probability_logits(

        [0.0, 0.5, 1.0]
    )

    assert result.shape == (3, 1)

    assert np.isfinite(result).all()


def test_calibrated_probability_range(
    trained_model,
):

    model, X, y = trained_model

    calibrator = fit_calibrator(

        model,

        X,

        y,
    )

    probabilities = calibrated_probabilities(

        model,

        calibrator,

        X,
    )

    assert len(probabilities) == len(X)

    assert (

        (probabilities >= 0)

        & (probabilities <= 1)

    ).all()


def test_uncalibrated_fallback(
    trained_model,
):

    model, X, _ = trained_model

    np.testing.assert_allclose(

        raw_probabilities(model, X),

        calibrated_probabilities(

            model,

            None,

            X,
        ),
    )


def test_calibration_comparison(
    trained_model,
):

    model, X, y = trained_model

    calibrator = fit_calibrator(

        model,

        X,

        y,
    )

    result = compare_calibration(

        model,

        calibrator,

        X,

        y,
    )

    assert 0 <= result["raw_brier"] <= 1

    assert 0 <= result["calibrated_brier"] <= 1


def test_single_class_calibration(
    trained_model,
):

    model, X, _ = trained_model

    with pytest.raises(ValueError):

        fit_calibrator(

            model,

            X,

            [0, 0, 0, 0],
        )