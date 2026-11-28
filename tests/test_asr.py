import tempfile
import unittest

from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock, patch

import numpy as np

from src.asr import (
    SpeechRecognizer,
    AudioInputError,
    NoSpeechError,
)


class TestASR(unittest.TestCase):

    def setUp(self):

        self.model = Mock()

        self.recognizer = SpeechRecognizer(
            model=self.model,
        )

        self.temp_dir = tempfile.TemporaryDirectory()

        self.addCleanup(
            self.temp_dir.cleanup
        )

        self.path = (
            Path(self.temp_dir.name) / "audio.wav"
        )

        self.path.write_bytes(b"test audio")

    def test_missing_file(self):

        with self.assertRaises(FileNotFoundError):

            self.recognizer.transcribe(
                self.path.with_name("missing.wav")
            )

    def test_empty_file(self):

        self.path.write_bytes(b"")

        with self.assertRaises(AudioInputError):

            self.recognizer.transcribe(
                self.path
            )

    @patch("src.asr.decode_audio")
    def test_invalid_audio(self, decode):

        decode.side_effect = ValueError(
            "Invalid audio"
        )

        with self.assertRaises(AudioInputError):

            self.recognizer.transcribe(
                self.path
            )

    @patch("src.asr.decode_audio")
    def test_transcription(self, decode):

        decode.return_value = np.ones(
            32000,
            dtype=np.float32,
        )

        self.model.transcribe.return_value = (
            iter([
                SimpleNamespace(text=" Hello"),
                SimpleNamespace(text=" world. "),
            ]),
            SimpleNamespace(language="en"),
        )

        result = self.recognizer.transcribe(
            self.path
        )

        self.assertEqual(
            result["text"],
            "Hello world.",
        )

        self.assertEqual(
            result["language"],
            "en",
        )

        self.assertEqual(
            result["duration_seconds"],
            2.0,
        )

    @patch("src.asr.decode_audio")
    def test_no_speech(self, decode):

        decode.return_value = np.zeros(
            16000,
            dtype=np.float32,
        )

        self.model.transcribe.return_value = (
            iter([]),
            SimpleNamespace(language="en"),
        )

        with self.assertRaises(NoSpeechError):

            self.recognizer.transcribe(
                self.path
            )


if __name__ == "__main__":
    unittest.main()
