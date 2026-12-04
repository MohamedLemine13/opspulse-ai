from pathlib import Path

import pandas as pd

from sklearn.ensemble import (
    RandomForestClassifier,
)

from sklearn.metrics import (
    average_precision_score,
)

from src.ml.dataset import (

    FEATURES,

    load_dataset,

    chronological_split,

    get_X_y,
)


PROJECT_ROOT = Path(
    __file__
).resolve().parents[2]


def main():

    df = load_dataset(

        PROJECT_ROOT

        / "data/processed/events.parquet"
    )

    train, validation, _ = (
        chronological_split(df)
    )

    X_train, y_train = get_X_y(train)

    X_val, y_val = get_X_y(validation)

    results = []

    experiments = {

        "all_features": FEATURES.copy()
    }

    for feature in FEATURES:

        experiments[f"without_{feature}"] = [

            column

            for column in FEATURES

            if column != feature
        ]

    for name, features in experiments.items():

        model = RandomForestClassifier(

            n_estimators=200,

            max_depth=8,

            min_samples_leaf=2,

            class_weight="balanced",

            random_state=42,

            n_jobs=4,
        )

        model.fit(

            X_train[features],

            y_train,
        )

        probabilities = model.predict_proba(

            X_val[features]

        )[:, 1]

        score = average_precision_score(

            y_val,

            probabilities,
        )

        results.append({

            "experiment": name,

            "features": ", ".join(features),

            "average_precision": score,
        })

    report = pd.DataFrame(results)

    baseline = report.loc[

        report["experiment"] == "all_features",

        "average_precision",

    ].iloc[0]

    report["difference_from_all_features"] = (

        report["average_precision"]

        - baseline
    )

    output = (

        PROJECT_ROOT

        / "reports/evaluation/feature_experiments.csv"
    )

    output.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    report.to_csv(

        output,

        index=False,
    )

    print(

        report.round(4).to_string(
            index=False
        )
    )


if __name__ == "__main__":
    main()