import asyncio
import logging
import os

from io import BytesIO

import httpx

from aiogram import Bot, Dispatcher, F
from aiogram.filters import CommandStart
from aiogram.exceptions import TelegramAPIError
from aiogram.types import Message


DEFAULT_API_URL = "http://127.0.0.1:8000"

MAX_AUDIO_SIZE = 10 * 1024 * 1024
MAX_AUDIO_DURATION = 120

logger = logging.getLogger(__name__)

THREAT_EVIDENCE = "признаки возможной угрозы"

LABEL_DESCRIPTIONS = {
    0: (
        "normal",
        "🟢 Нейтральное сообщение",
        "нейтральное сообщение",
        "Модель не обнаружила признаков оскорбительного содержания.",
    ),
    1: (
        "offensive",
        "🟠 Оскорбительное сообщение",
        "оскорбление",
        "Модель обнаружила признаки оскорбительной или грубой лексики.",
    ),
    2: (
        "hatespeech",
        "🔴 Язык вражды",
        "язык вражды",
        f"Модель обнаружила {THREAT_EVIDENCE}.",
    ),
}
RUSSIAN_FINDINGS = {
    "INSULT": "оскорбительное содержание",
    "THREAT": "признаки угрозы",
    "OBSCENITY": "признаки сексуально агрессивного содержания",
}
RUSSIAN_LABELS = {
    "NORMAL": (
        "🟢 Нейтральное сообщение",
        "нейтральное сообщение",
        "признаков токсичного содержания",
    ),
    "INSULT": (
        "🟠 Оскорбительное сообщение",
        "оскорбление",
        "признаки оскорбительной или унизительной лексики",
    ),
    "THREAT": (
        "🔴 Сообщение с угрозой",
        "угроза",
        THREAT_EVIDENCE,
    ),
    "OBSCENITY": (
        "🔴 Сексуально агрессивное содержание",
        "сексуально агрессивное содержание",
        "признаки описания сексуального насилия или угрозы такого насилия",
    ),
}


class ClassificationError(RuntimeError):
    pass


class AudioRejectedError(ClassificationError):
    pass


async def request_audio(
    client,
    filename,
    content,
    endpoint,
    *,
    params=None,
):

    try:

        response = await client.post(
            endpoint,
            params=params,
            files={
                "file": (
                    filename,
                    content,
                    "application/octet-stream",
                )
            },
        )

    except httpx.RequestError as error:

        raise ClassificationError(
            "Classification server unavailable"
        ) from error

    if response.status_code in (400, 413, 422):

        raise AudioRejectedError(
            "Audio rejected by server"
        )

    if response.status_code != 200:

        raise ClassificationError(
            "Unexpected server response"
        )

    try:

        return response.json()

    except ValueError as error:

        raise ClassificationError(
            "Invalid JSON response"
        ) from error

async def classify_audio(client, filename, content):
    label = await request_audio(client, filename, content, "/classify")
    if (
        type(label) is not int
        or label not in LABEL_DESCRIPTIONS
    ):

        raise ClassificationError(
            "Invalid classification label"
        )

    return label


def format_classification(heading, classes, explanation, transcription):
    prefix = "Класс" if len(classes) == 1 else "Классы"
    class_line = "; ".join(f"{code} — {title}" for code, title in classes)
    return f"{heading}\n\n{prefix}: {class_line}\n\n{explanation}\n\n{transcription}"


async def analyze_audio(client, filename, content, language):
    result = await request_audio(client, filename, content, "/analyze", params={"language": language})
    if not isinstance(result, dict) or not isinstance(result.get("text"), str):
        raise ClassificationError("Invalid transcription response")

    status = result.get("classification_status")
    detected = result.get("language")
    transcript = result["text"]
    if len(transcript) > 2800:
        transcript = transcript[:2800] + "…"
    transcription = f"📝 Расшифровка ({detected}):\n{transcript}"

    if status == "model_unavailable" and detected in ("ru", "en"):
        return f"{transcription}\n\nКлассификатор для этого языка ещё не установлен."
    if status == "unsupported_language" and isinstance(detected, str):
        return f"{transcription}\n\nКлассификация доступна только для русского и английского."
    if status == "classified" and detected == "en":
        label = result.get("english_label")
        if type(label) is int and label in LABEL_DESCRIPTIONS:
            code, heading, title, explanation = LABEL_DESCRIPTIONS[label]
            return format_classification(heading, [(code, title)], explanation, transcription)
    if status == "classified" and detected == "ru":
        labels = result.get("labels")
        if isinstance(labels, list) and labels and all(
            isinstance(label, str) and label in RUSSIAN_LABELS for label in labels
        ):
            if len(labels) == 1:
                label = labels[0]
                heading, title, evidence = RUSSIAN_LABELS[label]
                action = "не обнаружила" if label == "NORMAL" else "обнаружила"
                explanation = f"Модель {action} {evidence}."
                return format_classification(heading, [(label, title)], explanation, transcription)

            if "NORMAL" not in labels and len(set(labels)) == len(labels):
                findings = [RUSSIAN_FINDINGS[label] for label in labels]
                heading = f"🔴 Обнаружено: {', '.join(findings[:-1])} и {findings[-1]}"
                classes = [(label, RUSSIAN_LABELS[label][1]) for label in labels]
                evidence = [RUSSIAN_LABELS[label][2] for label in labels]
                explanation = f"Модель обнаружила {', '.join(evidence[:-1])}, а также {evidence[-1]}."
                return format_classification(heading, classes, explanation, transcription)

    raise ClassificationError("Invalid classification response")


def create_dispatcher(language="auto"):

    dp = Dispatcher()

    dp.message.filter(
        F.chat.type == "private"
    )

    @dp.message(CommandStart())
    async def start(message: Message):

        await message.answer(
            "👋 Привет!\n\n"
            "Я анализирую голосовые сообщения "
            "на русском и английском языках.\n\n"
            "Отправь голосовое сообщение "
            "или аудиофайл. Я пришлю расшифровку "
            "и результат классификации, если модель для этого языка установлена.\n\n"
            "Максимальная длительность: 2 минуты.\n"
            "Максимальный размер: 10 МиБ.\n\n"
            "Результат является оценкой "
            "ML-модели и может содержать ошибки."
        )

    @dp.message(F.voice | F.audio)
    async def handle_audio(
        message: Message,
        bot: Bot,
        api_client: httpx.AsyncClient,
    ):

        media = message.voice or message.audio

        if (
            media.file_size is not None
            and media.file_size > MAX_AUDIO_SIZE
        ):

            await message.answer(
                "Файл превышает допустимые 10 МиБ."
            )

            return

        if media.duration > MAX_AUDIO_DURATION:

            await message.answer(
                "Запись должна быть не длиннее "
                "двух минут."
            )

            return

        await message.answer(
            "🎧 Распознаю и анализирую сообщение..."
        )

        try:

            with BytesIO() as buffer:

                await bot.download(
                    media.file_id,
                    destination=buffer,
                    timeout=60,
                )

                content = buffer.getvalue()

            if not content:

                await message.answer(
                    "Получен пустой аудиофайл."
                )

                return

            if len(content) > MAX_AUDIO_SIZE:

                await message.answer(
                    "Файл превышает допустимый размер."
                )

                return

            filename = (
                "voice.ogg"
                if message.voice
                else "audio"
            )

            reply = await analyze_audio(
                api_client,
                filename,
                content,
                language,
            )

        except AudioRejectedError:

            await message.answer(
                "Не удалось распознать речь. "
                "Попробуй записать сообщение ещё раз."
            )

            return

        except ClassificationError:

            logger.warning(
                "Classification request failed"
            )

            await message.answer(
                "Сервер классификации временно "
                "недоступен."
            )

            return

        except TelegramAPIError:

            logger.warning(
                "Telegram download failed"
            )

            await message.answer(
                "Не удалось загрузить аудиофайл."
            )

            return

        await message.answer(reply)

    @dp.message()
    async def unsupported(message: Message):

        await message.answer(
            "Отправь голосовое сообщение "
            "или аудиофайл на русском или английском языке."
        )

    return dp


async def main():

    token = os.getenv("TELEGRAM_BOT_TOKEN")

    if not token:

        raise RuntimeError(
            "TELEGRAM_BOT_TOKEN is not configured"
        )

    api_url = os.getenv(
        "CLASSIFICATION_API_URL",
        DEFAULT_API_URL,
    )
    language = os.getenv("BOT_AUDIO_LANGUAGE", "auto")
    if language not in ("auto", "ru", "en"):
        raise RuntimeError("BOT_AUDIO_LANGUAGE must be auto, ru, or en")

    bot = Bot(token=token)

    dp = create_dispatcher(language)

    try:

        async with httpx.AsyncClient(
            base_url=api_url,
            timeout=httpx.Timeout(300, connect=10),
            trust_env=False,
        ) as client:

            await dp.start_polling(
                bot,
                api_client=client,
                close_bot_session=False,
                tasks_concurrency_limit=4,
            )

    finally:

        await bot.session.close()


if __name__ == "__main__":

    logging.basicConfig(
        level=logging.INFO
    )

    asyncio.run(main())
