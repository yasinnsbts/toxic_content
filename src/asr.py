import argparse
import json
import os

from pathlib import Path
from time import perf_counter

import numpy as np

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


MODEL_NAME = "base.en"
MULTILINGUAL_MODEL_NAME = "base"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

SAMPLE_RATE = 16000
BEAM_SIZE = 5
SUPPORTED_LANGUAGES = ("en", "ru")


class AudioInputError(ValueError):
    pass


class NoSpeechError(AudioInputError):
    pass


class SpeechRecognizer:

    def __init__(self, model=None, *, multilingual=False):
        self.model = model
        self.model_name = MULTILINGUAL_MODEL_NAME if multilingual else MODEL_NAME

    def transcribe(self, audio_path, *, language="en"):

        if language is not None and language not in SUPPORTED_LANGUAGES:
            raise ValueError("Only English and Russian speech recognition are supported")
        if self.model_name == MODEL_NAME and language != "en":
            raise ValueError("Russian and automatic detection require multilingual Whisper")

        path = Path(audio_path)

        if not path.is_file():
            raise FileNotFoundError(path)

        if path.stat().st_size == 0:
            raise AudioInputError("Audio file is empty")

        started = perf_counter()

        try:

            audio = decode_audio(
                str(path),
                sampling_rate=SAMPLE_RATE,
            )

        except Exception as error:

            raise AudioInputError(
                "Unable to decode audio"
            ) from error

        if audio.size == 0:
            raise AudioInputError("Audio contains no samples")

        if not np.isfinite(audio).all():
            raise AudioInputError("Invalid audio samples")

        duration = len(audio) / SAMPLE_RATE

        if self.model is None:
            self.model = WhisperModel(
                self.model_name,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
                cpu_threads=min(os.cpu_count() or 1, 8),
                num_workers=1,
            )

        if language is None:
            _, _, probabilities = self.model.detect_language(audio=audio)
            scores = dict(probabilities)
            language = max(SUPPORTED_LANGUAGES, key=scores.__getitem__)

        segments, _ = self.model.transcribe(
            audio,
            language=language,
            beam_size=BEAM_SIZE,
            vad_filter=True,
            condition_on_previous_text=False,
        )

        text = " ".join(
            segment.text.strip()
            for segment in segments
            if segment.text.strip()
        ).strip()

        if not text:
            raise NoSpeechError(
                "No speech recognized"
            )

        return {
            "text": text,
            "language": language,
            "duration_seconds": round(duration, 3),
            "processing_seconds": round(
                perf_counter() - started,
                3,
            ),
        }


def main():

    parser = argparse.ArgumentParser(
        description="English or Russian speech recognition"
    )

    parser.add_argument(
        "audio_path",
        type=Path,
    )
    parser.add_argument("--language", choices=("en", "ru", "auto"), default="en")

    args = parser.parse_args()

    recognizer = SpeechRecognizer(multilingual=args.language != "en")

    result = recognizer.transcribe(
        args.audio_path,
        language=None if args.language == "auto" else args.language,
    )

    print(
        json.dumps(
            result,
            ensure_ascii=False,
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
