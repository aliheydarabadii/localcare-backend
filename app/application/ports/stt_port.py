from typing import Protocol

from pydantic import BaseModel, Field


class TranscriptionSegment(BaseModel):
    start: float
    end: float
    text: str


class SpeechProcessingResult(BaseModel):
    original_text: str
    english_text: str
    detected_language: str | None = None
    language_probability: float | None = None
    original_segments: list[TranscriptionSegment] = Field(default_factory=list)
    english_segments: list[TranscriptionSegment] = Field(default_factory=list)
    translated_to_english: bool = False
    provider: str


class STTPort(Protocol):
    def process_audio_to_english(self, audio_path: str) -> SpeechProcessingResult:
        """Return original speech transcript and English text for local audio."""
