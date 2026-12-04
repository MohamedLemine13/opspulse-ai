import argparse
import json

from pathlib import Path

import joblib
import pandas as pd
import sklearn

from src.ml.dataset import (

    FEATURES,

    validate_features,
)

from src.ml.train import file_sha256

from src.evaluation.calibration import (
    calibrated_probabilities,
)

from src.evaluation.thresholds import (
    apply_threshold,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


class OptimizedPredictor:

    def __init__(
        self,
        model_path: Path,
        metadata_path: Path,
    ):

        self.metadata = json.loads(

            metadata_path.read_text(
                encoding="utf-8"
            )
        )

        if self.metadata["features"] != FEATURES:

            raise ValueError(
                "Invalid feature contract"
            )

        if (

            self.metadata["sklearn_version"]

            != sklearn.__version__
        ):

            raise RuntimeError(
                "Scikit-learn version mismatch"
            )

        if (

            file_sha256(model_path)

            != self.metadata["model_sha256"]
        ):

            raise ValueError(
                "Model fingerprint mismatch"
            )

        # Only load trusted local artifacts.

        artifact = joblib.load(
            model_path
        )

        if artifact["features"] != FEATURES:

            raise ValueError(
                "Artifact feature mismatch"
            )

        self.model = artifact["model"]

        self.calibrator = artifact[
            "calibrator"
        ]

        self.threshold = float(
            artifact["threshold"]
        )

        if (

            self.threshold

            != self.metadata["threshold"]
        ):

            raise ValueError(
                "Artifact threshold mismatch"
            )

    def predict(
        self,
        event: dict,
    ) -> dict:

        X = validate_features(

            pd.DataFrame([event])
        )

        probabilities = calibrated_probabilities(

            self.model,

            self.calibrator,

            X,
        )

        prediction = int(

            apply_threshold(

                probabilities,

                self.threshold,

            )[0]
        )

        return {

            "model": self.metadata[
                "model_name"
            ],

            "incident_probability": float(
                probabilities[0]
            ),

            "threshold": self.threshold,

            "calibrated": (
                self.calibrator is not None
            ),

            "prediction": prediction,

            "status": (

                "INCIDENT"

                if prediction == 1

                else "NORMAL"
            ),
        }


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--cpu",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--memory",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--error-rate",
        type=float,
        required=True,
    )

    parser.add_argument(
        "--latency",
        type=float,
        required=True,
    )

    args = parser.parse_args()

    directory = (

        PROJECT_ROOT

        / "models/optimized"
    )

    predictor = OptimizedPredictor(

        directory / "incident_model.joblib",

        directory / "model_metadata.json",
    )

    result = predictor.predict({

        "cpu_pct": args.cpu,

        "memory_pct": args.memory,

        "error_rate": args.error_rate,

        "p95_latency_ms": args.latency,
    })

    print(json.dumps(result, indent=4))


if __name__ == "__main__":
    main()