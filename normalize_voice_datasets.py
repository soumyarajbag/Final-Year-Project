from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pandas as pd


PARSELMOUTH_INPUT = Path("parselmouth_dataset.csv")
OPENSMILE_INPUT = Path("opensmile_dataset.csv")
PARSELMOUTH_OUTPUT = Path("parselmouth_dataset_normalized.csv")
OPENSMILE_OUTPUT = Path("opensmile_dataset_normalized.csv")
PARAMS_OUTPUT = Path("voice_dataset_normalization_params.json")
STATUS_COLUMN = "status"


def normalize(df: pd.DataFrame, feature_columns: list[str], feature_min: pd.Series, feature_max: pd.Series) -> pd.DataFrame:
    normalized = df.copy()
    denominator = feature_max - feature_min
    constant_columns = denominator[denominator == 0].index.tolist()
    denominator = denominator.replace(0, 1)

    normalized[feature_columns] = (normalized[feature_columns] - feature_min) / denominator
    if constant_columns:
        normalized[constant_columns] = 0.0
    normalized[STATUS_COLUMN] = df[STATUS_COLUMN]
    return normalized[df.columns]


def main() -> None:
    parselmouth = pd.read_csv(PARSELMOUTH_INPUT)
    opensmile = pd.read_csv(OPENSMILE_INPUT)

    if list(parselmouth.columns) != list(opensmile.columns):
        raise ValueError("Input datasets do not have identical column ordering.")
    if STATUS_COLUMN not in parselmouth.columns:
        raise ValueError(f"Missing required column: {STATUS_COLUMN}")

    feature_columns = [column for column in parselmouth.columns if column != STATUS_COLUMN]
    combined_values = pd.concat(
        [parselmouth[feature_columns], opensmile[feature_columns]],
        axis=0,
        ignore_index=True,
    )

    feature_min = combined_values.min(axis=0)
    feature_max = combined_values.max(axis=0)

    parselmouth_normalized = normalize(parselmouth, feature_columns, feature_min, feature_max)
    opensmile_normalized = normalize(opensmile, feature_columns, feature_min, feature_max)

    for name, df in (
        (PARSELMOUTH_OUTPUT.name, parselmouth_normalized),
        (OPENSMILE_OUTPUT.name, opensmile_normalized),
    ):
        values = df[feature_columns].to_numpy(dtype=float)
        if np.nanmin(values) < -1e-12 or np.nanmax(values) > 1 + 1e-12:
            raise ValueError(f"{name} contains normalized values outside [0, 1].")
        if df[STATUS_COLUMN].tolist() != (
            parselmouth[STATUS_COLUMN].tolist()
            if name == PARSELMOUTH_OUTPUT.name
            else opensmile[STATUS_COLUMN].tolist()
        ):
            raise ValueError(f"{name} changed status values.")

    parselmouth_normalized.to_csv(PARSELMOUTH_OUTPUT, index=False)
    opensmile_normalized.to_csv(OPENSMILE_OUTPUT, index=False)
    PARAMS_OUTPUT.write_text(
        json.dumps(
            {
                "algorithm": "normalized = (value - feature_min) / (feature_max - feature_min)",
                "scope": "Per-feature min and max are computed from the combined Parselmouth and OpenSMILE datasets.",
                "feature_min": {column: float(feature_min[column]) for column in feature_columns},
                "feature_max": {column: float(feature_max[column]) for column in feature_columns},
                "excluded_columns": [STATUS_COLUMN],
                "feature_columns": feature_columns,
            },
            indent=2,
        )
        + "\n"
    )

    print("normalization=per-feature shared min-max")
    print(f"wrote={PARSELMOUTH_OUTPUT},{OPENSMILE_OUTPUT}")
    print(f"params={PARAMS_OUTPUT}")


if __name__ == "__main__":
    main()
