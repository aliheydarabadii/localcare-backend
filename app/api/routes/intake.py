from fastapi import APIRouter, Depends, HTTPException, Request
from starlette.concurrency import run_in_threadpool

from app.api.audio_uploads import cleanup_audio_file, save_audio_upload
from app.api.dependencies import get_intake_service
from app.api.openapi import AUDIO_UPLOAD_OPENAPI_EXTRA
from app.api.schemas.intake import (
    AudioIntakeResponse,
    TranscriptRequest,
    TranscriptResponse,
    VitalsRequest,
    VitalsResponse,
)
from app.api.schemas.summaries import SBARSummaryResponse
from app.application.services.intake_service import IntakeService
from app.domain.models import Vitals


router = APIRouter(tags=["intake"])


@router.post(
    "/intake/{encounter_id}/transcript",
    response_model=TranscriptResponse,
    summary="Submit symptom transcript",
    description=(
        "Stores a manually supplied transcript, extracts structured intake data, "
        "and evaluates deterministic red-flag rules. Manual transcripts are "
        "treated as English for now. This endpoint does not make diagnoses or "
        "treatment recommendations."
    ),
)
def submit_transcript(
    encounter_id: str,
    payload: TranscriptRequest,
    service: IntakeService = Depends(get_intake_service),
) -> dict:
    try:
        return service.submit_transcript(encounter_id, payload.transcript)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/intake/{encounter_id}/audio",
    response_model=AudioIntakeResponse,
    summary="Submit symptom audio",
    description=(
        "Accepts one audio file, transcribes it locally in the original spoken "
        "language, automatically detects the language, translates non-English "
        "speech to English through Faster-Whisper task='translate', stores both "
        "transcripts, extracts structured intake data from English text, and "
        "evaluates deterministic red-flag rules. Manual language or translation "
        "provider selection is not accepted."
    ),
    openapi_extra=AUDIO_UPLOAD_OPENAPI_EXTRA,
)
async def submit_audio(
    encounter_id: str,
    request: Request,
    service: IntakeService = Depends(get_intake_service),
) -> dict:
    upload = await save_audio_upload(request)
    try:
        return await run_in_threadpool(service.submit_audio, encounter_id, upload.path)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    finally:
        cleanup_audio_file(upload.path)


@router.post(
    "/intake/{encounter_id}/vitals",
    response_model=VitalsResponse,
    summary="Submit vitals",
    description=(
        "Stores staff-entered vitals and evaluates deterministic red-flag rules."
    ),
)
def submit_vitals(
    encounter_id: str,
    payload: VitalsRequest,
    service: IntakeService = Depends(get_intake_service),
) -> dict:
    try:
        return service.submit_vitals(
            encounter_id,
            Vitals(**payload.model_dump()),
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc


@router.post(
    "/intake/{encounter_id}/summary",
    response_model=SBARSummaryResponse,
    summary="Generate SBAR summary",
    description=(
        "Generates a clinician-review SBAR intake summary using stored intake "
        "data. The summary is not a diagnosis."
    ),
)
def generate_summary(
    encounter_id: str,
    service: IntakeService = Depends(get_intake_service),
):
    try:
        return service.generate_summary(encounter_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
