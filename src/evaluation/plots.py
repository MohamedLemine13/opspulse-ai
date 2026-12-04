from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt

from sklearn.metrics import (

    RocCurveDisplay,

    PrecisionRecallDisplay,

    ConfusionMatrixDisplay,
)

from sklearn.calibration import (
    CalibrationDisplay,
)


def save_figure(
    figure,
    path: Path,
):

    path.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    figure.tight_layout()

    figure.savefig(

        path,

        dpi=150,
    )

    plt.close(figure)


def generate_plots(
    y_true,
    scores: dict,
    probabilities: dict,
    selected_predictions,
    output_dir: Path,
):

    # 1. ROC curves

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for name, values in scores.items():

        RocCurveDisplay.from_predictions(

            y_true,

            values,

            name=name,

            ax=ax,
        )

    ax.plot(

        [0, 1],

        [0, 1],

        linestyle="--",
    )

    ax.set_title(
        "ROC Curve Comparison"
    )

    save_figure(

        fig,

        output_dir / "roc_curves.png",
    )

    # 2. Precision-Recall curves

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for name, values in scores.items():

        PrecisionRecallDisplay.from_predictions(

            y_true,

            values,

            name=name,

            ax=ax,
        )

    ax.set_title(
        "Precision-Recall Comparison"
    )

    save_figure(

        fig,

        output_dir / "precision_recall.png",
    )

    # 3. Reliability diagram

    fig, ax = plt.subplots(
        figsize=(7, 5)
    )

    for name, values in probabilities.items():

        CalibrationDisplay.from_predictions(

            y_true,

            values,

            name=name,

            n_bins=5,

            strategy="quantile",

            ax=ax,
        )

    ax.set_title(
        "Probability Calibration"
    )

    save_figure(

        fig,

        output_dir / "calibration.png",
    )

    # 4. Confusion matrix

    fig, ax = plt.subplots(
        figsize=(6, 5)
    )

    ConfusionMatrixDisplay.from_predictions(

        y_true,

        selected_predictions,

        labels=[0, 1],

        display_labels=[
            "Normal", "Incident"
        ],

        ax=ax,
    )

    ax.set_title(
        "Selected Model Confusion Matrix"
    )

    save_figure(

        fig,

        output_dir / "confusion_matrix.png",
    )


def plot_thresholds(
    results,
    selected_threshold: float,
    output_path: Path,
    min_recall: float,
):

    results = results.sort_values(
        "threshold"
    )

    fig, ax = plt.subplots(
        figsize=(8, 5)
    )

    for metric in [

        "precision",

        "recall",

        "f1_score",
    ]:

        ax.plot(

            results["threshold"],

            results[metric],

            label=metric,
        )

    ax.axhline(

        min_recall,

        linestyle=":",

        label="Minimum recall",
    )

    ax.axvline(

        selected_threshold,

        linestyle="--",

        label="Selected threshold",
    )

    ax.set_xlabel(
        "Classification threshold"
    )

    ax.set_ylabel("Score")

    ax.set_title(
        "Classification Threshold Optimization"
    )

    ax.legend()

    save_figure(

        fig,

        output_path,
    )