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

LABEL_DESCRIPTIONS = {
    0: (
        "🟢 Нейтральное сообщение\n\n"
        "Класс: 0 — normal\n\n"
        "Модель не обнаружила признаков "
        "оскорбительного содержания."
    ),
    1: (
        "🟠 Оскорбительное сообщение\n\n"
        "Класс: 1 — offensive\n\n"
        "Модель обнаружила признаки "
        "оскорбительной или грубой лексики."
    ),
    2: (
        "🔴 Язык вражды\n\n"
        "Класс: 2 — hatespeech\n\n"
        "Модель обнаружила признаки "
        "враждебного высказывания "
        "в отношении социальной группы."
    ),
}


class ClassificationError(RuntimeError):
    pass


class AudioRejectedError(ClassificationError):
    pass


async def classify_audio(
    client,
    filename,
    content,
):

    try:

        response = await client.post(
            "/classify",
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

        label = response.json()

    except ValueError as error:

        raise ClassificationError(
            "Invalid JSON response"
        ) from error

    if (
        type(label) is not int
        or label not in LABEL_DESCRIPTIONS
    ):

        raise ClassificationError(
            "Invalid classification label"
        )

    return label


def create_dispatcher():

    dp = Dispatcher()

    dp.message.filter(
        F.chat.type == "private"
    )

    @dp.message(CommandStart())
    async def start(message: Message):

        await message.answer(
            "👋 Привет!\n\n"
            "Я анализирую голосовые сообщения "
            "на английском языке.\n\n"
            "Отправь голосовое сообщение "
            "или аудиофайл, и я определю "
            "один из трёх классов:\n\n"
            "🟢 Normal — нейтральное\n"
            "🟠 Offensive — оскорбительное\n"
            "🔴 Hatespeech — язык вражды\n\n"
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

            label = await classify_audio(
                api_client,
                filename,
                content,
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

        await message.answer(
            LABEL_DESCRIPTIONS[label]
        )

    @dp.message()
    async def unsupported(message: Message):

        await message.answer(
            "Отправь голосовое сообщение "
            "или аудиофайл на английском языке."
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

    bot = Bot(token=token)

    dp = create_dispatcher()

    try:

        async with httpx.AsyncClient(
            base_url=api_url,
            timeout=120,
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
