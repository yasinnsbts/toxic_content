import argparse
import json
import urllib.request

from pathlib import Path

import joblib
import pandas as pd

from scripts.prepare_data import main as prepare_data
from src.classical import fit_classical, predict_scores
from src.evaluation import calculate_metrics


ROOT = Path(__file__).resolve().parents[1]

DATASET_URL = (
    "https://raw.githubusercontent.com/"
    "hate-alert/HateXplain/"
    "01d742279dac941981f53806154481c0e15ee686/"
    "Data/dataset.json"
)

REFERENCE_MACRO_F1 = 0.7456389476047244


def main():

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--output-dir",
        type=Path,
        default=ROOT / "artifacts",
    )

    args = parser.parse_args()

    output_dir = args.output_dir.resolve()

    output_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    raw_path = ROOT / "data/raw/dataset.json"

    if not raw_path.exists():

        raw_path.parent.mkdir(
            parents=True,
            exist_ok=True,
        )

        print("Downloading HateXplain...")

        urllib.request.urlretrieve(
            DATASET_URL,
            raw_path,
        )

    prepare_data()

    train = pd.read_csv(
        ROOT / "data/processed/train.csv",
        keep_default_na=False,
    )

    validation = pd.read_csv(
        ROOT / "data/processed/validation.csv",
        keep_default_na=False,
    )

    model = fit_classical(
        train["clean_text"],
        train["label_id"],
    )

    scores = predict_scores(
        model,
        validation["clean_text"],
    )

    metrics = calculate_metrics(
        validation["label_id"],
        scores,
    )

    joblib.dump(
        model,
        output_dir / "classical.joblib",
        compress=3,
    )

    selection = {
        "model": "Classical ensemble",
        "selection_metric": "validation_macro_f1",
        "selection_source": (
            "Local comparative experiment 2026-11-28"
        ),
        "reference_validation_macro_f1": (
            REFERENCE_MACRO_F1
        ),
        "validation_macro_f1": metrics["macro_f1"],
    }

    (output_dir / "selected_model.json").write_text(
        json.dumps(selection, indent=2),
        encoding="utf-8",
    )

    print("\nValidation metrics:")

    print(
        json.dumps(
            metrics,
            indent=2,
        )
    )

    print("Artifacts:", output_dir)

    print("RUNTIME PREPARATION: PASS")


if __name__ == "__main__":
    main()
