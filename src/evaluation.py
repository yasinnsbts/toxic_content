import numpy as np

from sklearn.metrics import (
    accuracy_score,
    f1_score,
    average_precision_score,
    confusion_matrix,
)

from sklearn.preprocessing import label_binarize


LABELS = [0, 1, 2]

LABEL_NAMES = [
    "normal",
    "offensive",
    "hatespeech",
]


def calculate_metrics(y_true, scores):

    y_true = np.asarray(y_true)
    scores = np.asarray(scores)

    assert scores.shape == (len(y_true), 3)

    y_pred = np.argmax(scores, axis=1)

    y_binary = label_binarize(
        y_true,
        classes=LABELS,
    )

    return {
        "accuracy": float(
            accuracy_score(y_true, y_pred)
        ),
        "macro_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="macro",
                zero_division=0,
            )
        ),
        "weighted_f1": float(
            f1_score(
                y_true,
                y_pred,
                labels=LABELS,
                average="weighted",
                zero_division=0,
            )
        ),
        "pr_auc_macro_ap": float(
            average_precision_score(
                y_binary,
                scores,
                average="macro",
            )
        ),
    }


def calculate_confusion_matrix(y_true, scores):

    y_pred = np.argmax(scores, axis=1)

    return confusion_matrix(
        y_true,
        y_pred,
        labels=LABELS,
    )


def calculate_pr_auc(y_true, scores):

    from sklearn.metrics import precision_recall_curve, auc

    y_binary = label_binarize(
        y_true,
        classes=LABELS,
    )

    class_areas = []

    for i in range(len(LABELS)):

        precision, recall, _ = precision_recall_curve(
            y_binary[:, i],
            scores[:, i],
        )

        class_areas.append(
            auc(recall, precision)
        )

    return float(np.mean(class_areas))
