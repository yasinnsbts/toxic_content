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

    @patch("src.asr.decode_audio", return_value=np.ones(16000, dtype=np.float32))
    def test_multilingual_whisper_language(self, decode):
        recognizer = SpeechRecognizer(model=self.model, multilingual=True)
        self.model.transcribe.return_value = (
            [SimpleNamespace(text="Привет.")],
            SimpleNamespace(language="ru"),
        )

        self.assertEqual(recognizer.transcribe(self.path, language="ru")["language"], "ru")
        self.assertEqual(self.model.transcribe.call_args.kwargs["language"], "ru")
        self.model.detect_language.assert_not_called()

    @patch("src.asr.decode_audio", return_value=np.ones(16000, dtype=np.float32))
    def test_auto_language_only_considers_russian_and_english(self, decode):
        recognizer = SpeechRecognizer(model=self.model, multilingual=True)
        cases = [
            ("uk", 0.4, [("uk", 0.4), ("pl", 0.3), ("ru", 0.2), ("en", 0.1)], "ru"),
            ("pl", 0.4, [("pl", 0.4), ("uk", 0.3), ("en", 0.2), ("ru", 0.1)], "en"),
        ]
        self.model.transcribe.return_value = ([SimpleNamespace(text="Test.")], None)
        for detected, probability, alternatives, expected in cases:
            with self.subTest(detected=detected):
                self.model.detect_language.return_value = (detected, probability, alternatives)
                result = recognizer.transcribe(self.path, language=None)
                self.assertEqual(result["language"], expected)
                self.assertEqual(self.model.transcribe.call_args.kwargs["language"], expected)


if __name__ == "__main__":
    unittest.main()
