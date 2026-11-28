import json

from pathlib import Path
from threading import Lock

import joblib

from src.asr import (
    SpeechRecognizer,
    AudioInputError,
)

from src.classical import predict
from src.preprocessing import preprocess_text


MODEL_NAME = "Classical ensemble"

ROOT = Path(__file__).resolve().parents[1]


class AudioClassifier:

    def __init__(self, recognizer, model):

        self.recognizer = recognizer
        self.model = model
        self.lock = Lock()

    @classmethod
    def load(cls, artifacts_dir=None):

        artifacts_dir = (
            Path(artifacts_dir)
            if artifacts_dir is not None
            else ROOT / "artifacts"
        )

        selection_path = (
            artifacts_dir / "selected_model.json"
        )

        selection = json.loads(
            selection_path.read_text(
                encoding="utf-8"
            )
        )

        if (
            selection["model"] != MODEL_NAME
            or selection["selection_metric"]
            != "validation_macro_f1"
        ):

            raise RuntimeError(
                "Unexpected selected model"
            )

        model = joblib.load(
            artifacts_dir / "classical.joblib"
        )

        recognizer = SpeechRecognizer()

        return cls(
            recognizer=recognizer,
            model=model,
        )

    def classify(self, audio_path):

        with self.lock:

            transcription = (
                self.recognizer.transcribe(audio_path)
            )

            text = preprocess_text(
                transcription["text"]
            )

            if not text:
                raise AudioInputError(
                    "Empty text after preprocessing"
                )

            label = int(
                predict(
                    self.model,
                    [text],
                )[0]
            )

            if label not in (0, 1, 2):
                raise RuntimeError(
                    "Unexpected prediction"
                )

            return label
