import unittest

from unittest.mock import Mock, patch

from fastapi.testclient import TestClient

from src.asr import (
    AudioInputError,
    NoSpeechError,
)

from src.server import create_app


class TestServer(unittest.TestCase):

    def setUp(self):

        self.service = Mock()
        self.service.classify.return_value = 1

        self.factory = Mock(
            return_value=self.service
        )

        self.app = create_app(
            service_factory=self.factory
        )

        self.client = TestClient(self.app)

        self.client.__enter__()

        self.addCleanup(
            self.client.__exit__,
            None,
            None,
            None,
        )

    def upload(self, content=b"test audio"):

        return self.client.post(
            "/classify",
            files={
                "file": (
                    "voice.ogg",
                    content,
                    "audio/ogg",
                )
            },
        )

    def test_health(self):

        response = self.client.get("/health")

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(
            response.json()["status"],
            "ok",
        )

        self.factory.assert_called_once()

    def test_classification(self):

        response = self.upload()

        self.assertEqual(
            response.status_code,
            200,
        )

        self.assertEqual(response.json(), 1)
        self.assertIs(type(response.json()), int)

    def test_temporary_file_cleanup(self):

        self.upload()

        path = (
            self.service.classify.call_args.args[0]
        )

        self.assertFalse(path.exists())

    def test_empty_audio(self):

        response = self.upload(b"")

        self.assertEqual(
            response.status_code,
            400,
        )

        self.service.classify.assert_not_called()

    @patch("src.server.MAX_AUDIO_SIZE", 10)
    def test_large_audio(self):

        response = self.upload(b"x" * 11)

        self.assertEqual(
            response.status_code,
            413,
        )

        self.service.classify.assert_not_called()

    def test_invalid_audio(self):

        self.service.classify.side_effect = (
            AudioInputError("Invalid audio")
        )

        response = self.upload()

        self.assertEqual(
            response.status_code,
            422,
        )

    def test_no_speech(self):

        self.service.classify.side_effect = (
            NoSpeechError("No speech")
        )

        response = self.upload()

        self.assertEqual(
            response.status_code,
            422,
        )

        self.assertEqual(
            response.json()["detail"],
            "No speech recognized",
        )

    def test_missing_file(self):

        response = self.client.post("/classify")

        self.assertEqual(
            response.status_code,
            422,
        )


if __name__ == "__main__":
    unittest.main()
