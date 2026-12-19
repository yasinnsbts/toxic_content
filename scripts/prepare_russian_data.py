"""Read the Toxic Russian Comments text file and reproduce the notebook's CSV splits."""

import argparse
import hashlib
import json
import unicodedata
from pathlib import Path
from tempfile import TemporaryDirectory

import pandas as pd
from sklearn.model_selection import train_test_split


ROOT = Path(__file__).resolve().parents[1]
RAW_PATH = ROOT / "data/raw/dataset.txt"
OUTPUT_DIR = ROOT / "data/processed/russian"
LABELS = ("NORMAL", "INSULT", "THREAT", "OBSCENITY")
RANDOM_STATE = 42


def load_dataset(path):
    rows = []
    with path.open(encoding="utf-8-sig") as source:
        for row_id, line in enumerate(source, start=1):
            parts = line.rstrip("\n").split(maxsplit=1)
            if not parts:
                continue

            tokens = parts[0].split(",")
            labels = {token.removeprefix("__label__") for token in tokens}
            if (
                any(not token.startswith("__label__") for token in tokens)
                or not labels.issubset(LABELS)
                or len(labels) != len(tokens)
                or ("NORMAL" in labels and len(labels) > 1)
            ):
                raise ValueError(f"Invalid labels on line {row_id}")

            raw_text = parts[1] if len(parts) == 2 else ""
            clean_text = " ".join(unicodedata.normalize("NFC", raw_text).split())
            rows.append({
                "row_id": row_id,
                "raw_text": raw_text,
                "clean_text": clean_text,
                "labels": " + ".join(label for label in LABELS if label in labels),
                **{label: int(label in labels) for label in LABELS},
                "text_key": clean_text.casefold(),
            })

    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source", type=Path, default=RAW_PATH, help="Path to the dataset text file")
    args = parser.parse_args()

    if not args.source.is_file():
        parser.error(f"Dataset text file not found: {args.source}")
    with args.source.open("rb") as source:
        checksum = hashlib.file_digest(source, "sha256").hexdigest()
    raw = load_dataset(args.source)
    nonempty = raw.loc[raw["text_key"].ne("")]
    counts = nonempty.groupby("text_key")["labels"].transform("nunique")
    consistent = nonempty.loc[counts.eq(1)]
    clean = consistent.drop_duplicates("text_key").reset_index(drop=True)

    train, holdout = train_test_split(
        clean, test_size=0.30, stratify=clean["labels"], random_state=RANDOM_STATE,
    )
    validation, test = train_test_split(
        holdout, test_size=0.50, stratify=holdout["labels"], random_state=RANDOM_STATE,
    )
    splits = {"train": train, "validation": validation, "test": test}
    keys = pd.concat([split["text_key"] for split in splits.values()])
    if len(keys) != len(clean) or not keys.is_unique:
        raise RuntimeError("Dataset split contains missing or duplicate documents")

    metadata = {
        "dataset": "Toxic Russian Comments",
        "language": "ru",
        "source": "https://www.kaggle.com/datasets/alexandersemiletov/toxic-russian-comments",
        "raw_sha256": checksum,
        "random_state": RANDOM_STATE,
        "label_columns": LABELS,
        "encoding": "utf-8-sig",
        "raw_records": len(raw),
        "empty_texts": len(raw) - len(nonempty),
        "conflicting_rows": len(nonempty) - len(consistent),
        "duplicate_rows": len(consistent) - len(clean),
        "total_records": len(clean),
        "splits": {name: len(split) for name, split in splits.items()},
        "label_counts": {
            name: {label: int(split[label].sum()) for label in LABELS}
            for name, split in splits.items()
        },
    }

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=OUTPUT_DIR) as staging:
        staged = Path(staging)
        for name, split in splits.items():
            split.drop(columns="text_key").to_csv(
                staged / f"{name}.csv", index=False, encoding="utf-8-sig",
            )
        (staged / "dataset_info.json").write_text(
            json.dumps(metadata, ensure_ascii=False, indent=2) + "\n", encoding="utf-8",
        )
        for filename in ("train.csv", "validation.csv", "test.csv", "dataset_info.json"):
            (staged / filename).replace(OUTPUT_DIR / filename)

    print(f"Raw data: {args.source}")
    print(f"Prepared splits: {OUTPUT_DIR}")
    for name, split in splits.items():
        print(f"{name}: {len(split):,}")


if __name__ == "__main__":
    main()
