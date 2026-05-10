from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import encounters, health, intake, otc, patients, stt, triage
from app.core.config import get_settings
from app.core.logging import configure_logging
from app.infrastructure.db.database import init_db


OPENAPI_DESCRIPTION = """
LocalCare Intake Copilot is a fully local clinical intake backend.

It collects patient intake data, transcribes local audio in the original spoken
language, uses Faster-Whisper speech translation to produce English text when
needed, extracts structured symptoms, evaluates deterministic red-flag rules,
and generates clinician-review SBAR summaries in English.

Safety: this API does not diagnose, prioritize, recommend treatment, or replace
licensed clinical judgment. Speech recognition and language detection may be
inaccurate; clinical staff must review transcripts and generated summaries.
"""

OPENAPI_TAGS = [
    {"name": "health", "description": "Local service health checks."},
    {"name": "patients", "description": "Patient record creation."},
    {"name": "encounters", "description": "Encounter creation and retrieval."},
    {
        "name": "intake",
        "description": "Transcript, audio, vitals, and summary intake workflow.",
    },
    {
        "name": "stt",
        "description": "Standalone local speech-to-text transcription.",
    },
    {
        "name": "triage",
        "description": "Experimental local triage-support category classification.",
    },
    {
        "name": "otc",
        "description": "OTC RAG suggestions based on DailyMed excerpts.",
    },
]


def create_app(init_database: bool = True) -> FastAPI:
    settings = get_settings()
    configure_logging(settings.log_level)

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        if init_database:
            init_db()
        yield

    app = FastAPI(
        title=settings.app_name,
        description=OPENAPI_DESCRIPTION,
        version="0.1.0",
        openapi_tags=OPENAPI_TAGS,
        lifespan=lifespan,
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.cors_allow_origins(),
        allow_origin_regex=settings.CORS_ALLOW_ORIGIN_REGEX,
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    app.include_router(health.router)
    app.include_router(patients.router)
    app.include_router(encounters.router)
    app.include_router(intake.router)
    app.include_router(otc.router)
    app.include_router(stt.router)
    app.include_router(triage.router)
    return app


app = create_app()
