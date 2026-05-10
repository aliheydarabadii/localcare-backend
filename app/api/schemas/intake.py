from pydantic import BaseModel, Field

from app.application.ports.stt_port import TranscriptionSegment
from app.domain.models import ClinicalExtraction, RedFlag, Vitals


class TranscriptRequest(BaseModel):
    transcript: str = Field(min_length=1)


class TranscriptResponse(BaseModel):
    encounter_id: str
    transcript: str
    original_transcript: str
    english_transcript: str
    detected_language: str | None = None
    translated_to_english: bool
    clinical_extraction: ClinicalExtraction
    missing_questions: list[str] = Field(default_factory=list)
    red_flags: list[RedFlag]


class AudioIntakeResponse(BaseModel):
    encounter_id: str
    original_transcript: str
    english_transcript: str
    detected_language: str | None = None
    language_probability: float | None = None
    translated_to_english: bool
    original_segments: list[TranscriptionSegment] = Field(default_factory=list)
    english_segments: list[TranscriptionSegment] = Field(default_factory=list)
    clinical_extraction: ClinicalExtraction
    missing_questions: list[str] = Field(default_factory=list)
    red_flags: list[RedFlag] = Field(default_factory=list)


class VitalsRequest(BaseModel):
    blood_pressure_systolic: int | None = Field(default=None, ge=0)
    blood_pressure_diastolic: int | None = Field(default=None, ge=0)
    heart_rate: int | None = Field(default=None, ge=0)
    respiratory_rate: int | None = Field(default=None, ge=0)
    spo2: int | None = Field(default=None, ge=0, le=100)
    temperature_c: float | None = None
    pain_score: int | None = Field(default=None, ge=0, le=10)


class VitalsResponse(BaseModel):
    encounter_id: str
    vitals: Vitals
    red_flags: list[RedFlag]
