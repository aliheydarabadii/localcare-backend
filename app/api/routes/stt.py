from fastapi import APIRouter, Depends, Request
from starlette.concurrency import run_in_threadpool

from app.api.audio_uploads import cleanup_audio_file, save_audio_upload
from app.api.dependencies import get_stt
from app.api.openapi import AUDIO_UPLOAD_OPENAPI_EXTRA
from app.api.schemas.stt import SpeechProcessingResponse
from app.application.ports.stt_port import STTPort


router = APIRouter(tags=["stt"])


@router.post(
    "/stt/transcribe",
    response_model=SpeechProcessingResponse,
    summary="Transcribe and translate audio locally",
    description=(
        "Accepts one audio file and uses Faster-Whisper locally for original "
        "language transcription plus English speech translation when needed. "
        "Manual language or translation-provider selection is not accepted."
    ),
    openapi_extra=AUDIO_UPLOAD_OPENAPI_EXTRA,
)
async def transcribe_audio(
    request: Request,
    stt: STTPort = Depends(get_stt),
) -> SpeechProcessingResponse:
    upload = await save_audio_upload(request)
    try:
        result = await run_in_threadpool(stt.process_audio_to_english, upload.path)
        return SpeechProcessingResponse(**result.model_dump())
    finally:
        cleanup_audio_file(upload.path)
