import numpy as np

from sklearn.linear_model import LogisticRegression

from sklearn.metrics import brier_score_loss


def raw_probabilities(model, X):

    incident_index = list(
        model.classes_
    ).index(1)

    return model.predict_proba(
        X
    )[:, incident_index]


def probability_logits(probabilities):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    probabilities = np.clip(
        probabilities,
        1e-6,
        1 - 1e-6,
    )

    logits = np.log(

        probabilities
        / (1 - probabilities)
    )

    return logits.reshape(-1, 1)


def fit_calibrator(
    model,
    X_calibration,
    y_calibration,
):

    if len(np.unique(y_calibration)) != 2:

        raise ValueError(
            "Calibration requires both classes"
        )

    probabilities = raw_probabilities(
        model,
        X_calibration,
    )

    calibrator = LogisticRegression(
        max_iter=1000,
        random_state=42,
    )

    calibrator.fit(

        probability_logits(probabilities),

        y_calibration,
    )

    return calibrator


def calibrated_probabilities(
    model,
    calibrator,
    X,
):

    probabilities = raw_probabilities(
        model,
        X,
    )

    if calibrator is None:
        return probabilities

    index = list(
        calibrator.classes_
    ).index(1)

    return calibrator.predict_proba(

        probability_logits(probabilities)

    )[:, index]


def compare_calibration(
    model,
    calibrator,
    X,
    y,
) -> dict:

    raw = raw_probabilities(
        model,
        X,
    )

    calibrated = calibrated_probabilities(

        model,
        calibrator,
        X,
    )

    raw_brier = float(
        brier_score_loss(y, raw)
    )

    calibrated_brier = float(
        brier_score_loss(y, calibrated)
    )

    return {

        "raw_brier": raw_brier,

        "calibrated_brier": calibrated_brier,

        "use_calibration": (
            calibrated_brier < raw_brier
        ),
    }