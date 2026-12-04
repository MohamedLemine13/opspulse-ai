import pandas as pd

from sklearn.model_selection import (
    GridSearchCV,
    TimeSeriesSplit,
)

from src.ml.models import create_models

from src.ml.dataset import get_X_y


PARAMETER_GRIDS = {

    "logistic_regression": {

        "classifier__C": [
            0.01, 0.1, 1.0, 10.0
        ],

        "classifier__class_weight": [
            None, "balanced"
        ],
    },

    "random_forest": {

        "n_estimators": [
            100, 200
        ],

        "max_depth": [
            4, 8, None
        ],

        "min_samples_leaf": [
            1, 4
        ],

        "class_weight": [
            None, "balanced"
        ],
    },
}


def split_fit_calibration(
    train: pd.DataFrame,
    calibration_size: int = 150,
):

    if not 0 < calibration_size < len(train):
        raise ValueError(
            "Invalid calibration size"
        )

    ordered = train.sort_values(
        ["timestamp", "event_id"]
    )

    fit = ordered.iloc[
        :-calibration_size
    ].copy()

    calibration = ordered.iloc[
        -calibration_size:
    ].copy()

    if (
        fit["timestamp"].max()
        >= calibration["timestamp"].min()
    ):

        raise ValueError(
            "Calibration boundary overlaps"
        )

    for part in [fit, calibration]:

        if part["incident_label"].nunique() != 2:

            raise ValueError(
                "Both classes are required"
            )

    return fit, calibration


def tune_models(
    fit: pd.DataFrame,
    n_splits: int = 3,
    parameter_grids=None,
    n_jobs: int = 2,
):

    X, y = get_X_y(fit)

    if not fit["timestamp"].is_monotonic_increasing:
        raise ValueError(
            "Training data must be chronological"
        )

    grids = (
        PARAMETER_GRIDS
        if parameter_grids is None
        else parameter_grids
    )

    splitter = TimeSeriesSplit(
        n_splits=n_splits,
    )

    # Verify that both classes exist in every fold.

    for train_idx, val_idx in splitter.split(X):

        if (
            y.iloc[train_idx].nunique() != 2
            or y.iloc[val_idx].nunique() != 2
        ):

            raise ValueError(
                "Cross-validation fold lacks a class"
            )

        if (
            fit.iloc[train_idx]["timestamp"].max()
            >= fit.iloc[val_idx]["timestamp"].min()
        ):

            raise ValueError(
                "Temporal overlap in CV fold"
            )

    candidates = create_models()

    tuned_models = {}

    reports = []

    for name, grid in grids.items():

        print(f"Tuning {name}...")

        model = candidates[name]

        # Avoid excessive nested parallelism.

        if name == "random_forest":
            model.set_params(n_jobs=1)

        search = GridSearchCV(

            estimator=model,

            param_grid=grid,

            scoring="average_precision",

            cv=splitter,

            n_jobs=n_jobs,

            refit=True,

            error_score="raise",

            return_train_score=True,
        )

        search.fit(X, y)

        tuned_models[name] = (
            search.best_estimator_
        )

        report = pd.DataFrame(
            search.cv_results_
        )

        report["model"] = name

        reports.append(
            report[[
                "model",
                "params",
                "mean_train_score",
                "mean_test_score",
                "std_test_score",
                "rank_test_score",
                "mean_fit_time",
            ]]
        )

        print(
            "Best parameters:",
            search.best_params_,
        )

        print(
            "Best CV Average Precision:",
            round(search.best_score_, 4),
        )

    return (
        tuned_models,
        pd.concat(
            reports,
            ignore_index=True,
        ),
    )