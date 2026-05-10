from pydantic import BaseModel, Field

from app.application.ports.stt_port import TranscriptionSegment


class SpeechProcessingResponse(BaseModel):
    original_text: str
    english_text: str
    detected_language: str | None = None
    language_probability: float | None = None
    original_segments: list[TranscriptionSegment] = Field(default_factory=list)
    english_segments: list[TranscriptionSegment] = Field(default_factory=list)
    translated_to_english: bool
    provider: str
