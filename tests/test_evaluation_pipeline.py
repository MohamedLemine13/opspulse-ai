import pandas as pd
import pytest

from src.generate_raw_data import (
    generate_valid_events,
)

from src.prepare_data import (
    prepare_dataframe,
)

from src.evaluation.stress_data import (
    generate_stress_dataset,
)

from src.evaluation.benchmark import (

    run_evaluation,

    select_optimized_candidate,
)

from src.evaluation.predict import (
    OptimizedPredictor,
)


@pytest.fixture(scope="module")
def evaluation_artifacts(
    tmp_path_factory,
):

    root = tmp_path_factory.mktemp(
        "evaluation_pipeline"
    )

    input_path = root / "events.parquet"

    stress_path = root / "stress.parquet"

    models_dir = root / "models"

    reports_dir = root / "reports"

    original = prepare_dataframe(

        generate_valid_events()
    )

    original.to_parquet(

        input_path,

        index=False,
    )

    generate_stress_dataset().to_parquet(

        stress_path,

        index=False,
    )

    small_grids = {

        "logistic_regression": {

            "classifier__C": [
                0.1, 1.0
            ],
        },

        "random_forest": {

            "n_estimators": [20],

            "max_depth": [4],

            "min_samples_leaf": [2],
        },
    }

    summary = run_evaluation(

        input_path,

        stress_path,

        models_dir,

        reports_dir,

        min_recall=0.80,

        parameter_grids=small_grids,
    )

    return {

        "summary": summary,

        "models_dir": models_dir,

        "reports_dir": reports_dir,
    }


def test_model_selection():

    results = pd.DataFrame([

        {
            "model": "tuned_random_forest",

            "precision": 0.95,

            "recall": 0.70,

            "f1_score": 0.806,
        },

        {
            "model": "tuned_logistic_regression",

            "precision": 0.85,

            "recall": 0.90,

            "f1_score": 0.874,
        },
    ])

    selected = select_optimized_candidate(

        results,

        min_recall=0.80,
    )

    assert selected == (
        "tuned_logistic_regression"
    )


def test_validation_recall(
    evaluation_artifacts,
):

    summary = evaluation_artifacts[
        "summary"
    ]

    assert summary["validation_recall"] >= 0.80


def test_saved_artifacts(
    evaluation_artifacts,
):

    models = evaluation_artifacts[
        "models_dir"
    ]

    reports = evaluation_artifacts[
        "reports_dir"
    ]

    assert (

        models / "incident_model.joblib"

    ).exists()

    assert (

        models / "model_metadata.json"

    ).exists()

    assert (

        reports / "evaluation_summary.json"

    ).exists()

    assert (

        reports / "independent_test_metrics.csv"

    ).exists()

    assert (

        reports / "figures/roc_curves.png"

    ).exists()


def test_independent_results(
    evaluation_artifacts,
):

    reports = evaluation_artifacts[
        "reports_dir"
    ]

    results = pd.read_csv(

        reports / "independent_test_metrics.csv"
    )

    assert len(results) == 6

    assert results["f1_score"].between(

        0, 1

    ).all()


def test_optimized_inference(
    evaluation_artifacts,
):

    directory = evaluation_artifacts[
        "models_dir"
    ]

    predictor = OptimizedPredictor(

        directory / "incident_model.joblib",

        directory / "model_metadata.json",
    )

    result = predictor.predict({

        "cpu_pct": 95.0,

        "memory_pct": 80.0,

        "error_rate": 0.20,

        "p95_latency_ms": 1500.0,
    })

    assert result["prediction"] in [0, 1]

    assert 0 <= result["incident_probability"] <= 1

    assert result["prediction"] == int(

        result["incident_probability"]

        >= result["threshold"]
    )


def test_saved_inference_matches_evaluation(
    evaluation_artifacts,
):

    directory = evaluation_artifacts[
        "models_dir"
    ]

    reports = evaluation_artifacts[
        "reports_dir"
    ]

    predictor = OptimizedPredictor(

        directory / "incident_model.joblib",

        directory / "model_metadata.json",
    )

    rows = pd.read_csv(

        reports / "stress_predictions.csv"
    )

    for _, row in rows.head(10).iterrows():

        event = {

            feature: row[feature]

            for feature in predictor.metadata[
                "features"
            ]
        }

        result = predictor.predict(event)

        assert result["prediction"] == row[
            "prediction"
        ]

        assert result["incident_probability"] == (
            pytest.approx(row["probability"])
        )