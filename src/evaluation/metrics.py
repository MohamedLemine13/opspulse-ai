import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    brier_score_loss,
)

from src.ml.metrics import calculate_metrics


def evaluate_predictions(
    y_true,
    y_pred,
    scores=None,
    probabilities=None,
) -> dict:
    """Calculate classification and ranking metrics."""

    y_true = np.asarray(y_true)
    y_pred = np.asarray(y_pred)

    if y_true.size == 0:
        raise ValueError("Empty evaluation dataset")

    if y_true.shape != y_pred.shape:
        raise ValueError("Prediction shape mismatch")

    if not np.isin(y_true, [0, 1]).all():
        raise ValueError("Invalid target labels")

    if not np.isin(y_pred, [0, 1]).all():
        raise ValueError("Invalid predictions")

    result = calculate_metrics(
        y_true,
        y_pred,
    )

    tp = result["tp"]
    tn = result["tn"]
    fp = result["fp"]
    fn = result["fn"]

    result.update({

        "roc_auc": None,

        "average_precision": None,

        "brier_score": None,

        "false_positive_rate": (
            fp / (fp + tn)
            if fp + tn > 0
            else 0.0
        ),

        "false_negative_rate": (
            fn / (fn + tp)
            if fn + tp > 0
            else 0.0
        ),

        "alert_rate": float(
            y_pred.mean()
        ),

        "alerts_per_1000": float(
            y_pred.mean() * 1000
        ),
    })

    if scores is not None:

        scores = np.asarray(
            scores,
            dtype=float,
        )

        if scores.shape != y_true.shape:
            raise ValueError("Invalid score shape")

        if not np.isfinite(scores).all():
            raise ValueError("Invalid scores")

        if len(np.unique(y_true)) == 2:

            result["roc_auc"] = float(
                roc_auc_score(y_true, scores)
            )

            result["average_precision"] = float(
                average_precision_score(
                    y_true, scores
                )
            )

    if probabilities is not None:

        probabilities = np.asarray(
            probabilities,
            dtype=float,
        )

        if probabilities.shape != y_true.shape:
            raise ValueError(
                "Invalid probability shape"
            )

        if not np.isfinite(probabilities).all():
            raise ValueError("Invalid probabilities")

        if not (
            (probabilities >= 0)
            & (probabilities <= 1)
        ).all():

            raise ValueError(
                "Probabilities must be between 0 and 1"
            )

        result["brier_score"] = float(
            brier_score_loss(
                y_true,
                probabilities,
            )
        )

    return result