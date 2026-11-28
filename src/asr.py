import argparse
import json

from pathlib import Path
from time import perf_counter

import numpy as np

from faster_whisper import WhisperModel
from faster_whisper.audio import decode_audio


MODEL_NAME = "base.en"
DEVICE = "cpu"
COMPUTE_TYPE = "int8"

SAMPLE_RATE = 16000
BEAM_SIZE = 5


class AudioInputError(ValueError):
    pass


class NoSpeechError(AudioInputError):
    pass


class SpeechRecognizer:

    def __init__(self, model=None):

        self.model = (
            model
            if model is not None
            else WhisperModel(
                MODEL_NAME,
                device=DEVICE,
                compute_type=COMPUTE_TYPE,
                cpu_threads=4,
                num_workers=1,
            )
        )

    def transcribe(self, audio_path):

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

        segments, info = self.model.transcribe(
            audio,
            language="en",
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
            "language": info.language,
            "duration_seconds": round(duration, 3),
            "processing_seconds": round(
                perf_counter() - started,
                3,
            ),
        }


def main():

    parser = argparse.ArgumentParser(
        description="English speech recognition"
    )

    parser.add_argument(
        "audio_path",
        type=Path,
    )

    args = parser.parse_args()

    recognizer = SpeechRecognizer()

    result = recognizer.transcribe(
        args.audio_path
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
