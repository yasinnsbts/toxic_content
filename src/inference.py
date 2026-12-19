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

            return self.classify_text(transcription["text"])

    def classify_text(self, text):
        text = preprocess_text(text)
        if not text:
            raise AudioInputError("Empty text after preprocessing")

        label = int(predict(self.model, [text])[0])
        if label not in (0, 1, 2):
            raise RuntimeError("Unexpected prediction")
        return label


class AudioAnalysis:
    def __init__(self, english, *, bundle_dir=None):
        self.english = english
        self.bundle_dir = Path(bundle_dir) if bundle_dir is not None else ROOT / "artifacts" / "russian"
        self.recognizer = SpeechRecognizer(multilingual=True)
        self.russian = None
        self.lock = Lock()

    @property
    def russian_available(self):
        return self.russian is not None or all(
            (self.bundle_dir / filename).is_file()
            for filename in (
                "model.json", "tfidf.npz", "bilstm.pt",
                "rubert/config.json", "rubert/model.safetensors", "rubert/tokenizer.json",
            )
        )

    def transcribe(self, audio_path, language):
        with self.lock:
            return self.recognizer.transcribe(audio_path, language=None if language == "auto" else language)

    def analyze(self, audio_path, language):
        result = self.transcribe(audio_path, language)
        detected = result["language"]
        result.update(labels=[], english_label=None, classification_status="model_unavailable")

        if detected == "en" and self.english is not None:
            result["english_label"] = self.english.classify_text(result["text"])
            result["classification_status"] = "classified"
        elif detected == "ru" and self.russian_available:
            with self.lock:
                if self.russian is None:
                    from src.russian import RussianClassifier

                    self.russian = RussianClassifier(self.bundle_dir)
            result["labels"] = self.russian.predict(result["text"])
            result["classification_status"] = "classified"
        elif detected not in ("en", "ru"):
            result["classification_status"] = "unsupported_language"

        return result
