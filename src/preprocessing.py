import re


LABEL_TO_ID = {
    "normal": 0,
    "offensive": 1,
    "hatespeech": 2,
}

ID_TO_LABEL = {
    value: key
    for key, value in LABEL_TO_ID.items()
}


def preprocess_text(text: str) -> str:
    """Normalize text before classification."""

    text = text.lower()

    text = text.replace("<user>", " ")
    text = text.replace("<number>", " number ")
    text = text.replace("<percent>", " percent ")

    text = re.sub(r"\s+", " ", text).strip()

    return text
