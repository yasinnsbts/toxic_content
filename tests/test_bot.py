import unittest

import httpx

from src.bot import (
    analyze_audio,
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

    async def test_russian_analysis_reports_transcript_and_labels(self):
        payload = {"language": "ru", "text": "Привет."}

        def handler(request):
            self.assertEqual(request.url.path, "/analyze")
            self.assertEqual(request.url.params["language"], "ru")
            return httpx.Response(200, json=payload)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler), base_url="http://testserver") as client:
            payload["classification_status"] = "model_unavailable"
            reply = await analyze_audio(client, "voice.ogg", b"audio", "ru")
            self.assertIn("Привет.", reply)
            self.assertIn("ещё не установлен", reply)

            for label, heading in (
                ("NORMAL", "🟢 Нейтральное сообщение"),
                ("INSULT", "🟠 Оскорбительное сообщение"),
                ("THREAT", "🔴 Сообщение с угрозой"),
                ("OBSCENITY", "🔴 Сексуально агрессивное содержание"),
            ):
                with self.subTest(label=label):
                    payload.update(classification_status="classified", labels=[label])
                    reply = await analyze_audio(client, "voice.ogg", b"audio", "ru")
                    self.assertTrue(reply.startswith(f"{heading}\n\nКласс: {label} — "))
                    self.assertIn("Модель ", reply)
                    self.assertTrue(reply.endswith("📝 Расшифровка (ru):\nПривет."))

            payload.update(classification_status="classified", labels=["INSULT", "THREAT"])
            reply = await analyze_audio(client, "voice.ogg", b"audio", "ru")
            self.assertTrue(reply.startswith("🔴 Обнаружено: оскорбительное содержание и признаки угрозы"))
            self.assertIn("Привет.", reply)
            self.assertIn("Классы: INSULT — оскорбление; THREAT — угроза", reply)

            payload["labels"] = ["INSULT", "OBSCENITY"]
            reply = await analyze_audio(client, "voice.ogg", b"audio", "ru")
            self.assertTrue(reply.startswith(
                "🔴 Обнаружено: оскорбительное содержание и признаки сексуально агрессивного содержания"
            ))
            self.assertIn("Классы: INSULT — оскорбление; OBSCENITY — сексуально агрессивное содержание", reply)
            self.assertIn(
                "Модель обнаружила признаки оскорбительной или унизительной лексики, "
                "а также признаки описания сексуального насилия или угрозы такого насилия.",
                reply,
            )
            self.assertEqual(reply.count("Модель обнаружила"), 1)

    async def test_english_analysis_translates_class_labels(self):
        for label, expected in (
            (0, "normal — нейтральное сообщение"),
            (1, "offensive — оскорбление"),
            (2, "hatespeech — язык вражды"),
        ):
            with self.subTest(label=label):
                transport = httpx.MockTransport(lambda request: httpx.Response(200, json={
                    "language": "en", "text": "Hello.", "classification_status": "classified",
                    "english_label": label,
                }))
                async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as client:
                    reply = await analyze_audio(client, "voice.ogg", b"audio", "en")
                    self.assertIn(f"\n\nКласс: {expected}\n\n", reply)
                    if label == 2:
                        self.assertIn("Модель обнаружила признаки возможной угрозы.", reply)
                    self.assertTrue(reply.endswith("📝 Расшифровка (en):\nHello."))


if __name__ == "__main__":
    unittest.main()
