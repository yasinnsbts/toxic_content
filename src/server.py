import logging
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import (
    FastAPI,
    File,
    HTTPException,
    Request,
    UploadFile,
)

from src.asr import (
    AudioInputError,
    NoSpeechError,
)

from src.inference import (
    AudioClassifier,
    MODEL_NAME,
)


MAX_AUDIO_SIZE = 10 * 1024 * 1024

logger = logging.getLogger(__name__)


def create_app(service_factory=AudioClassifier.load):

    @asynccontextmanager
    async def lifespan(app):

        logger.info("Loading ASR and classifier")

        app.state.service = service_factory()

        logger.info("Models loaded successfully")

        yield

        app.state.service = None

    app = FastAPI(
        title="Toxic Content Classification API",
        version="1.0.0",
        description=(
            "English audio transcription "
            "and toxic content classification"
        ),
        lifespan=lifespan,
    )

    @app.get("/health")
    def health():

        return {
            "status": "ok",
            "model": MODEL_NAME,
        }

    @app.post("/classify")
    def classify(
        request: Request,
        file: UploadFile = File(...),
    ) -> int:

        data = file.file.read(
            MAX_AUDIO_SIZE + 1
        )

        if not data:

            raise HTTPException(
                status_code=400,
                detail="Audio file is empty",
            )

        if len(data) > MAX_AUDIO_SIZE:

            raise HTTPException(
                status_code=413,
                detail="Audio file exceeds 10 MiB",
            )

        try:

            with tempfile.TemporaryDirectory(
                prefix="toxic_audio_"
            ) as directory:

                audio_path = (
                    Path(directory) / "input.audio"
                )

                audio_path.write_bytes(data)

                label = (
                    request.app.state.service.classify(
                        audio_path
                    )
                )

            return label

        except NoSpeechError:

            raise HTTPException(
                status_code=422,
                detail="No speech recognized",
            )

        except AudioInputError:

            raise HTTPException(
                status_code=422,
                detail="Invalid audio",
            )

        except Exception:

            logger.exception(
                "Audio classification failed"
            )

            raise HTTPException(
                status_code=500,
                detail="Classification failed",
            )

    return app


app = create_app()
