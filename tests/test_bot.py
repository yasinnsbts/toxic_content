import unittest

import httpx

from src.bot import (
    classify_audio,
    ClassificationError,
    AudioRejectedError,
    LABEL_DESCRIPTIONS,
    create_dispatcher,
)


class TestBot(unittest.IsolatedAsyncioTestCase):

    async def request(self, status, payload):

        def handler(request):

            self.assertEqual(
                request.method,
                "POST",
            )

            self.assertEqual(
                request.url.path,
                "/classify",
            )

            self.assertIn(
                "multipart/form-data",
                request.headers["content-type"],
            )

            self.assertIn(
                b"test audio",
                request.content,
            )

            return httpx.Response(
                status,
                json=payload,
            )

        transport = httpx.MockTransport(
            handler
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:

            return await classify_audio(
                client,
                "voice.ogg",
                b"test audio",
            )

    async def test_all_labels(self):

        for label in (0, 1, 2):

            with self.subTest(label=label):

                result = await self.request(
                    200,
                    label,
                )

                self.assertEqual(
                    result,
                    label,
                )

                self.assertIn(
                    label,
                    LABEL_DESCRIPTIONS,
                )

    async def test_invalid_label(self):

        for payload in (3, -1, True, "1", None):

            with self.subTest(payload=payload):

                with self.assertRaises(
                    ClassificationError
                ):

                    await self.request(
                        200,
                        payload,
                    )

    async def test_invalid_audio(self):

        with self.assertRaises(
            AudioRejectedError
        ):

            await self.request(
                422,
                {"detail": "Invalid audio"},
            )

    async def test_server_error(self):

        with self.assertRaises(
            ClassificationError
        ):

            await self.request(
                500,
                {"detail": "Server error"},
            )

    async def test_connection_error(self):

        def handler(request):

            raise httpx.ConnectError(
                "Connection refused",
                request=request,
            )

        transport = httpx.MockTransport(
            handler
        )

        async with httpx.AsyncClient(
            transport=transport,
            base_url="http://testserver",
        ) as client:

            with self.assertRaises(
                ClassificationError
            ):

                await classify_audio(
                    client,
                    "voice.ogg",
                    b"test audio",
                )

    def test_dispatcher(self):

        dp = create_dispatcher()

        self.assertEqual(
            len(dp.message.handlers),
            3,
        )


if __name__ == "__main__":
    unittest.main()
