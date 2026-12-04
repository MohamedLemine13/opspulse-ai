import numpy as np
import pandas as pd

from src.evaluation.metrics import (
    evaluate_predictions,
)


def build_error_frame(
    dataset: pd.DataFrame,
    predictions,
    probabilities=None,
) -> pd.DataFrame:

    result = dataset.copy().reset_index(
        drop=True
    )

    predictions = np.asarray(
        predictions,
        dtype=int,
    )

    if len(result) != len(predictions):

        raise ValueError(
            "Prediction length mismatch"
        )

    result["prediction"] = predictions

    if probabilities is not None:

        result["probability"] = np.asarray(
            probabilities
        )

    actual = result["incident_label"]

    predicted = result["prediction"]

    result["error_type"] = np.select(

        [

            (actual == 1) & (predicted == 1),

            (actual == 0) & (predicted == 0),

            (actual == 0) & (predicted == 1),

            (actual == 1) & (predicted == 0),
        ],

        [
            "TP", "TN", "FP", "FN"
        ],

        default="UNKNOWN",
    )

    result["hour_utc"] = pd.to_datetime(

        result["timestamp"],

        utc=True,

    ).dt.hour

    return result


def summarize_errors(
    errors: pd.DataFrame,
    group_column: str,
) -> pd.DataFrame:

    reports = []

    for group, subset in errors.groupby(
        group_column
    ):

        metrics = evaluate_predictions(

            subset["incident_label"],

            subset["prediction"],
        )

        reports.append({

            group_column: group,

            "total_events": len(subset),

            "actual_incidents": int(

                subset[
                    "incident_label"
                ].sum()
            ),

            **metrics,
        })

    return pd.DataFrame(reports).sort_values(

        "fn",

        ascending=False,
    )