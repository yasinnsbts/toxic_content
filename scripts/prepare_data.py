import json
import hashlib

from collections import Counter
from pathlib import Path

import pandas as pd

from sklearn.model_selection import train_test_split

from src.preprocessing import (
    preprocess_text,
    LABEL_TO_ID,
)


ROOT = Path(__file__).resolve().parents[1]

RAW_PATH = ROOT / "data/raw/dataset.json"
OUTPUT_DIR = ROOT / "data/processed"

RANDOM_STATE = 42

EXPECTED_SHA256 = (
    "63bb3340fee0ec469b09690d04cb68f7c"
    "187787dd8b83807f071892c084967fb"
)


def main():
    checksum = hashlib.sha256(
        RAW_PATH.read_bytes()
    ).hexdigest()

    assert checksum == EXPECTED_SHA256, "Wrong dataset version"

    with RAW_PATH.open(encoding="utf-8") as f:
        data = json.load(f)

    print("===== DATASET PREPARATION =====")
    print("Raw records:", len(data))

    rows = []

    for post_id, item in data.items():
        labels = [
            ann["label"]
            for ann in item["annotators"]
        ]

        label, agreement = Counter(
            labels
        ).most_common(1)[0]

        if agreement < 2:
            continue

        raw_text = " ".join(item["post_tokens"])

        rows.append({
            "post_id": post_id,
            "raw_text": raw_text,
            "clean_text": preprocess_text(raw_text),
            "label": label,
            "label_id": LABEL_TO_ID[label],
            "agreement": agreement,
        })

    df = pd.DataFrame(rows)

    print("Majority labels:", len(df))

    # Remove conflicting labels.
    label_counts = (
        df.groupby("clean_text")["label"]
        .nunique()
    )

    conflicting_texts = label_counts[
        label_counts > 1
    ].index

    df = df[
        ~df["clean_text"].isin(conflicting_texts)
    ].copy()

    # Remove duplicates.
    df = df.drop_duplicates(
        subset=["clean_text"]
    ).reset_index(drop=True)

    df = df[df["clean_text"] != ""].copy()

    print("Conflicting texts:", len(conflicting_texts))
    print("After cleaning:", len(df))

    # Keep unanimous annotations.
    df = df[df["agreement"] == 3].copy()

    print("High-confidence records:", len(df))
    print(df["label"].value_counts())

    # Train / Validation / Test.
    train, temp = train_test_split(
        df,
        test_size=0.30,
        random_state=RANDOM_STATE,
        stratify=df["label"],
    )

    validation, test = train_test_split(
        temp,
        test_size=0.50,
        random_state=RANDOM_STATE,
        stratify=temp["label"],
    )

    splits = {
        "train": train,
        "validation": validation,
        "test": test,
    }

    # Check dataset integrity.
    assert len(df) == 9818
    assert len(train) == 6872
    assert len(validation) == 1473
    assert len(test) == 1473

    train_texts = set(train["clean_text"])
    val_texts = set(validation["clean_text"])
    test_texts = set(test["clean_text"])

    assert train_texts.isdisjoint(val_texts)
    assert train_texts.isdisjoint(test_texts)
    assert val_texts.isdisjoint(test_texts)

    assert sum(map(len, splits.values())) == len(df)

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True,
    )

    print("\n===== DATA SPLITS =====")

    for name, split in splits.items():
        path = OUTPUT_DIR / f"{name}.csv"

        split.to_csv(
            path,
            index=False,
            encoding="utf-8",
        )

        print(f"\n{name.upper()}: {len(split)}")
        print(split["label"].value_counts())
        print("Saved:", path.name)

    metadata = {
        "dataset": "HateXplain",
        "raw_sha256": checksum,
        "random_state": RANDOM_STATE,
        "annotation_agreement": 3,
        "total_records": len(df),
        "label_to_id": LABEL_TO_ID,
        "splits": {
            name: len(split)
            for name, split in splits.items()
        },
    }

    with (
        OUTPUT_DIR / "dataset_info.json"
    ).open("w", encoding="utf-8") as f:
        json.dump(
            metadata,
            f,
            indent=2,
        )

    print("\nDATA LEAKAGE CHECK: PASS")
    print("DATASET PREPARATION: PASS")


if __name__ == "__main__":
    main()
