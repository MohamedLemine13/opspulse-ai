from pathlib import Path

import numpy as np
import pandas as pd


SERVICES = [

    "payment-api",

    "auth-service",

    "user-service",

    "database-service",

    "notification-service",
]


SCENARIOS = [

    # name, count, label,
    # CPU mean, memory mean,
    # error rate mean, latency mean

    (
        "normal", 350, 0,
        40, 50, 0.015, 300
    ),

    (
        "expected_cpu_workload", 150, 0,
        91, 65, 0.025, 700
    ),

    (
        "healthy_caching", 100, 0,
        55, 92, 0.020, 450
    ),

    (
        "high_traffic", 100, 0,
        75, 75, 0.040, 1250
    ),

    (
        "service_failure", 100, 1,
        75, 80, 0.250, 2200
    ),

    (
        "cpu_overload", 80, 1,
        92, 70, 0.045, 850
    ),

    (
        "memory_degradation", 70, 1,
        60, 94, 0.060, 950
    ),

    (
        "subtle_degradation", 50, 1,
        72, 78, 0.075, 950
    ),
]


def generate_stress_dataset(
    seed: int = 2027,
) -> pd.DataFrame:

    rng = np.random.default_rng(seed)

    events = []

    for scenario in SCENARIOS:

        (
            name,
            count,
            label,
            cpu_mean,
            memory_mean,
            error_mean,
            latency_mean,
        ) = scenario

        for _ in range(count):

            event = {

                "service": rng.choice(
                    SERVICES
                ),

                "cpu_pct": float(

                    np.clip(

                        rng.normal(
                            cpu_mean, 8
                        ),

                        0, 100,
                    )
                ),

                "memory_pct": float(

                    np.clip(

                        rng.normal(
                            memory_mean, 8
                        ),

                        0, 100,
                    )
                ),

                "error_rate": float(

                    np.clip(

                        rng.normal(
                            error_mean, 0.025
                        ),

                        0, 1,
                    )
                ),

                "p95_latency_ms": float(

                    max(

                        0,

                        rng.normal(

                            latency_mean,

                            250,
                        )
                    )
                ),

                "incident_label": label,

                "scenario": name,
            }

            events.append(event)

    df = pd.DataFrame(events)

    df = df.iloc[

        rng.permutation(len(df))

    ].reset_index(drop=True)

    df["event_id"] = [

        f"STRESS-{index:06d}"

        for index in range(
            1, len(df) + 1
        )
    ]

    df["timestamp"] = pd.date_range(

        "2026-03-01",

        periods=len(df),

        freq="5min",

        tz="UTC",
    )

    return df


def main():

    project_root = (
        Path(__file__).resolve().parents[2]
    )

    output = (

        project_root

        / "data/evaluation/stress_events.parquet"
    )

    output.parent.mkdir(

        parents=True,

        exist_ok=True,
    )

    df = generate_stress_dataset()

    df.to_parquet(

        output,

        index=False,

        coerce_timestamps="us",
    )

    print("Stress dataset generated")

    print("Total observations:", len(df))

    print(
        df.groupby("scenario")[
            "incident_label"
        ].agg(["count", "sum"])
    )

    print("Output:", output)


if __name__ == "__main__":
    main()