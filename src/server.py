import logging
import tempfile

from contextlib import asynccontextmanager
from pathlib import Path
from typing import Literal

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
    AudioAnalysis,
    AudioClassifier,
    MODEL_NAME,
)


MAX_AUDIO_SIZE = 10 * 1024 * 1024

logger = logging.getLogger(__name__)


Language = Literal["auto", "en", "ru"]


def create_app(service_factory=AudioClassifier.load, analysis_factory=AudioAnalysis):

    @asynccontextmanager
    async def lifespan(app):

        try:
            service = service_factory()
        except FileNotFoundError:
            logger.info("English classifier unavailable; run python -m scripts.prepare_runtime")
            service = None

        app.state.service = service
        app.state.analysis = analysis_factory(service)
        try:
            yield
        finally:
            app.state.service = None
            app.state.analysis = None

    app = FastAPI(
        title="Toxic Content Classification API",
        version="1.1.0",
        description="English and Russian audio transcription and toxic content classification",
        lifespan=lifespan,
    )

    @app.get("/health")
    def health(request: Request):

        return {
            "status": "ok",
            "model": MODEL_NAME if request.app.state.service is not None else None,
            "classification": {
                "en": request.app.state.service is not None,
                "ru": request.app.state.analysis.russian_available,
            },
        }

    def process_audio(file, operation):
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

                return operation(audio_path)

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

            logger.exception("Audio processing failed")

            raise HTTPException(
                status_code=500,
                detail="Audio processing failed",
            )

    @app.post("/classify")
    def classify(request: Request, file: UploadFile = File(...)) -> int:
        service = request.app.state.service
        if service is None:
            raise HTTPException(status_code=503, detail="English classifier is not installed")
        return process_audio(file, service.classify)

    @app.post("/transcribe")
    def transcribe(request: Request, file: UploadFile = File(...), language: Language = "auto"):
        analysis = request.app.state.analysis
        return process_audio(file, lambda path: analysis.transcribe(path, language))

    @app.post("/analyze")
    def analyze(request: Request, file: UploadFile = File(...), language: Language = "auto"):
        analysis = request.app.state.analysis
        return process_audio(file, lambda path: analysis.analyze(path, language))

    return app


app = create_app()
