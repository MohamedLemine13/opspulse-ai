import numpy as np
import pandas as pd

from src.ml.metrics import calculate_metrics


def apply_threshold(
    probabilities,
    threshold: float,
):

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    if not 0 <= threshold <= 1:
        raise ValueError(
            "Threshold must be between 0 and 1"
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

    return (
        probabilities >= threshold
    ).astype(int)


def evaluate_thresholds(
    y_true,
    probabilities,
) -> pd.DataFrame:

    probabilities = np.asarray(
        probabilities,
        dtype=float,
    )

    # Test every distinct probability as well
    # as the two boundary thresholds.

    thresholds = np.unique(

        np.concatenate([

            [0.0, 0.5, 1.0],

            probabilities,
        ])
    )

    results = []

    for threshold in thresholds:

        predictions = apply_threshold(

            probabilities,

            float(threshold),
        )

        metrics = calculate_metrics(

            y_true,

            predictions,
        )

        results.append({

            "threshold": float(threshold),

            **metrics,

            "alert_rate": float(
                predictions.mean()
            ),
        })

    return pd.DataFrame(results)


def select_threshold(
    results: pd.DataFrame,
    min_recall: float = 0.80,
) -> dict:

    if not 0 < min_recall <= 1:

        raise ValueError(
            "Minimum recall must be in (0, 1]"
        )

    eligible = results[

        results["recall"] >= min_recall
    ]

    if eligible.empty:

        raise ValueError(
            "No threshold meets the recall requirement"
        )

    ranked = eligible.sort_values(

        by=[

            "precision",

            "recall",

            "f1_score",

            "threshold",
        ],

        ascending=False,
    )

    return ranked.iloc[0].to_dict()