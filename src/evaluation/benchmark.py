import argparse
import json

from pathlib import Path

import joblib
import numpy as np
import pandas as pd
import sklearn

from src.ml.dataset import (
    FEATURES,
    load_dataset,
    chronological_split,
    get_X_y,
    summarize_dataset,
)

from src.ml.models import (
    create_models,
    fit_model,
    predict_labels,
    baseline_predictions,
)

from src.ml.train import file_sha256

from src.evaluation.metrics import (
    evaluate_predictions,
)

from src.evaluation.tuning import (
    split_fit_calibration,
    tune_models,
)

from src.evaluation.calibration import (
    raw_probabilities,
    fit_calibrator,
    calibrated_probabilities,
    compare_calibration,
)

from src.evaluation.thresholds import (
    apply_threshold,
    evaluate_thresholds,
    select_threshold,
)

from src.evaluation.error_analysis import (
    build_error_frame,
    summarize_errors,
)

from src.evaluation.plots import (
    generate_plots,
    plot_thresholds,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


def save_json(data, path):

    path.parent.mkdir(
        parents=True,
        exist_ok=True,
    )

    path.write_text(

        json.dumps(data, indent=4),

        encoding="utf-8",
    )


def evaluate_candidate(
    name,
    model,
    X,
    y,
    threshold=0.5,
    calibrator=None,
):

    if name == "rule_based":

        predictions = baseline_predictions(X)

        return (

            evaluate_predictions(
                y,
                predictions,
            ),

            predictions,

            None,

            None,
        )

    if name == "isolation_forest":

        predictions = predict_labels(
            name,
            model,
            X,
        )

        scores = -model.decision_function(X)

        return (

            evaluate_predictions(

                y,

                predictions,

                scores=scores,
            ),

            predictions,

            scores,

            None,
        )

    probabilities = calibrated_probabilities(

        model,

        calibrator,

        X,
    )

    predictions = apply_threshold(

        probabilities,

        threshold,
    )

    return (

        evaluate_predictions(

            y,

            predictions,

            scores=probabilities,

            probabilities=probabilities,
        ),

        predictions,

        probabilities,

        probabilities,
    )


def evaluate_all(
    candidates,
    dataset,
):

    X, y = get_X_y(dataset)

    results = []

    outputs = {}

    for name, config in candidates.items():

        metrics, predictions, scores, probabilities = (
            evaluate_candidate(

                name,

                config["model"],

                X,

                y,

                threshold=config.get(
                    "threshold", 0.5
                ),

                calibrator=config.get(
                    "calibrator"
                ),
            )
        )

        results.append({

            "model": name,

            "threshold": config.get(
                "threshold"
            ),

            **metrics,
        })

        outputs[name] = {

            "predictions": predictions,

            "scores": scores,

            "probabilities": probabilities,
        }

    return pd.DataFrame(results), outputs


def select_optimized_candidate(
    validation_results,
    min_recall,
):

    eligible = validation_results[

        validation_results["model"].str.startswith(
            "tuned_"
        )

        &

        (
            validation_results["recall"]
            >= min_recall
        )
    ]

    if eligible.empty:

        raise ValueError(
            "No optimized candidate meets "
            "the recall requirement"
        )

    ranked = eligible.sort_values(

        [
            "precision",
            "recall",
            "f1_score",
            "model",
        ],

        ascending=[
            False, False, False, True
        ],
    )

    return str(
        ranked.iloc[0]["model"]
    )


def run_evaluation(
    input_path: Path,
    stress_path: Path,
    models_dir: Path,
    reports_dir: Path,
    min_recall: float = 0.80,
    parameter_grids=None,
):

    if not 0 < min_recall <= 1:
        raise ValueError("Invalid recall target")

    models_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    reports_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # ---------------------------------
    # 1. Load and split original data
    # ---------------------------------

    dataset = load_dataset(input_path)

    train, validation, historical_test = (
        chronological_split(dataset)
    )

    fit, calibration = split_fit_calibration(
        train
    )

    X_train, y_train = get_X_y(train)

    X_cal, y_cal = get_X_y(calibration)

    X_val, y_val = get_X_y(validation)

    split_summary = {

        "fit": summarize_dataset(fit),

        "calibration": summarize_dataset(
            calibration
        ),

        "validation": summarize_dataset(
            validation
        ),

        "historical_test": summarize_dataset(
            historical_test
        ),
    }

    save_json(

        split_summary,

        reports_dir / "split_summary.json",
    )

    # ---------------------------------
    # 2. Reproduce Stage 4 configurations
    # ---------------------------------

    candidates = {

        "rule_based": {
            "model": None,
        }
    }

    for name, model in create_models().items():

        print(f"Training fixed {name}...")

        model = fit_model(

            name,

            model,

            X_train,

            y_train,
        )

        candidates[name] = {

            "model": model,
        }

        if name != "isolation_forest":

            candidates[name]["threshold"] = 0.5

    # ---------------------------------
    # 3. Hyperparameter optimization
    # ---------------------------------

    tuned_models, tuning_report = tune_models(

        fit,

        parameter_grids=parameter_grids,
    )

    tuning_report.to_csv(

        reports_dir
        / "hyperparameter_results.csv",

        index=False,
    )

    calibration_reports = []

    threshold_reports = []

    # ---------------------------------
    # 4. Calibration and threshold search
    # ---------------------------------

    for name, model in tuned_models.items():

        tuned_name = f"tuned_{name}"

        calibrator = fit_calibrator(

            model,

            X_cal,

            y_cal,
        )

        calibration_result = compare_calibration(

            model,

            calibrator,

            X_val,

            y_val,
        )

        calibration_reports.append({

            "model": tuned_name,

            **calibration_result,
        })

        if not calibration_result["use_calibration"]:

            calibrator = None

        probabilities = calibrated_probabilities(

            model,

            calibrator,

            X_val,
        )

        threshold_results = evaluate_thresholds(

            y_val,

            probabilities,
        )

        best_threshold = select_threshold(

            threshold_results,

            min_recall=min_recall,
        )

        threshold_results["model"] = tuned_name

        threshold_reports.append(
            threshold_results
        )

        candidates[tuned_name] = {

            "model": model,

            "calibrator": calibrator,

            "threshold": float(
                best_threshold["threshold"]
            ),
        }

        print(
            tuned_name,
            "threshold:",
            best_threshold["threshold"],
        )

    calibration_df = pd.DataFrame(
        calibration_reports
    )

    calibration_df.to_csv(

        reports_dir / "calibration_results.csv",

        index=False,
    )

    threshold_df = pd.concat(

        threshold_reports,

        ignore_index=True,
    )

    threshold_df.to_csv(

        reports_dir / "threshold_results.csv",

        index=False,
    )

    # ---------------------------------
    # 5. Select model on validation only
    # ---------------------------------

    validation_results, _ = evaluate_all(

        candidates,

        validation,
    )

    validation_results.to_csv(

        reports_dir / "validation_metrics.csv",

        index=False,
    )

    best_name = select_optimized_candidate(

        validation_results,

        min_recall,
    )

    selected = candidates[best_name]

    print("\nSELECTED MODEL:", best_name)

    print(
        "Selected threshold:",
        selected["threshold"],
    )

    print("\nVALIDATION RESULTS")

    print(
        validation_results.round(4)
        .to_string(index=False)
    )

    # ---------------------------------
    # 6. Save the frozen model
    # ---------------------------------

    artifact = {

        "model": selected["model"],

        "calibrator": selected.get(
            "calibrator"
        ),

        "threshold": selected["threshold"],

        "features": FEATURES,
    }

    model_path = (

        models_dir / "incident_model.joblib"
    )

    joblib.dump(

        artifact,

        model_path,

        compress=3,
    )

    metadata = {

        "model_name": best_name,

        "features": FEATURES,

        "threshold": selected["threshold"],

        "calibrated": (
            selected.get("calibrator")
            is not None
        ),

        "minimum_validation_recall": min_recall,

        "sklearn_version": sklearn.__version__,

        "dataset_sha256": file_sha256(
            input_path
        ),

        "model_sha256": file_sha256(
            model_path
        ),

        "split_summary": split_summary,
    }

    save_json(

        metadata,

        models_dir / "model_metadata.json",
    )

    # ---------------------------------
    # 7. Historical benchmark
    # ---------------------------------

    historical_results, _ = evaluate_all(

        candidates,

        historical_test,
    )

    historical_results.to_csv(

        reports_dir
        / "historical_test_metrics.csv",

        index=False,
    )

    # ---------------------------------
    # 8. Independent synthetic evaluation
    # ---------------------------------

    stress = load_dataset(stress_path)

    original_ids = set(dataset["event_id"])

    stress_ids = set(stress["event_id"])

    if not original_ids.isdisjoint(stress_ids):

        raise ValueError(
            "Evaluation dataset contains "
            "overlapping event IDs"
        )

    if (
        stress["timestamp"].min()
        <= dataset["timestamp"].max()
    ):

        raise ValueError(
            "Stress dataset is not chronologically later"
        )

    if stress["incident_label"].nunique() != 2:

        raise ValueError(
            "Stress dataset must contain both classes"
        )

    stress_results, stress_outputs = evaluate_all(

        candidates,

        stress,
    )

    stress_results.to_csv(

        reports_dir
        / "independent_test_metrics.csv",

        index=False,
    )

    print("\nINDEPENDENT EVALUATION")

    print(

        stress_results.round(4)
        .to_string(index=False)
    )

    # ---------------------------------
    # 9. Detailed error analysis
    # ---------------------------------

    selected_outputs = stress_outputs[
        best_name
    ]

    errors = build_error_frame(

        stress,

        selected_outputs["predictions"],

        selected_outputs["probabilities"],
    )

    errors.to_csv(

        reports_dir / "stress_predictions.csv",

        index=False,
    )

    for column, filename in [

        ("service", "service_errors.csv"),

        ("hour_utc", "hourly_errors.csv"),

        ("scenario", "scenario_errors.csv"),
    ]:

        summarize_errors(

            errors,

            column,

        ).to_csv(

            reports_dir / filename,

            index=False,
        )

    # ---------------------------------
    # 10. Generate evaluation plots
    # ---------------------------------

    scores = {

        name: output["scores"]

        for name, output in stress_outputs.items()

        if output["scores"] is not None
    }

    X_stress, y_stress = get_X_y(stress)

    probabilities = {

        "selected_uncalibrated": (
            raw_probabilities(

                selected["model"],

                X_stress,
            )
        ),

        "selected_deployed": (
            selected_outputs["probabilities"]
        ),
    }

    figures = reports_dir / "figures"

    generate_plots(

        y_stress,

        scores,

        probabilities,

        selected_outputs["predictions"],

        figures,
    )

    plot_thresholds(

        threshold_df[

            threshold_df["model"] == best_name
        ],

        selected["threshold"],

        figures / "thresholds.png",

        min_recall,
    )

    # ---------------------------------
    # 11. Generate summary
    # ---------------------------------

    validation_row = validation_results.loc[

        validation_results["model"] == best_name

    ].iloc[0]

    stress_row = stress_results.loc[

        stress_results["model"] == best_name

    ].iloc[0]

    summary = {

        "selected_model": best_name,

        "threshold": selected["threshold"],

        "minimum_validation_recall": min_recall,

        "validation_recall": float(
            validation_row["recall"]
        ),

        "validation_precision": float(
            validation_row["precision"]
        ),

        "validation_f1": float(
            validation_row["f1_score"]
        ),

        "stress_recall": float(
            stress_row["recall"]
        ),

        "stress_precision": float(
            stress_row["precision"]
        ),

        "stress_f1": float(
            stress_row["f1_score"]
        ),

        "meets_recall_on_stress_data": bool(

            stress_row["recall"] >= min_recall
        ),

        "stress_dataset_sha256": file_sha256(
            stress_path
        ),

        "stress_rows": len(stress),
    }

    save_json(

        summary,

        reports_dir / "evaluation_summary.json",
    )

    print("\nEVALUATION SUMMARY")

    print(json.dumps(summary, indent=4))

    return summary


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(

        "--min-recall",

        type=float,

        default=0.80,
    )

    args = parser.parse_args()

    run_evaluation(

        input_path=(

            PROJECT_ROOT

            / "data/processed/events.parquet"
        ),

        stress_path=(

            PROJECT_ROOT

            / "data/evaluation/stress_events.parquet"
        ),

        models_dir=(

            PROJECT_ROOT / "models/optimized"
        ),

        reports_dir=(

            PROJECT_ROOT / "reports/evaluation"
        ),

        min_recall=args.min_recall,
    )


if __name__ == "__main__":
    main()