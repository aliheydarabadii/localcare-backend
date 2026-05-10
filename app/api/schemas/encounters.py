from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.api.schemas.patients import PatientResponse
from app.api.schemas.summaries import SBARSummaryResponse
from app.domain.models import ClinicalExtraction, RedFlag, Vitals


class EncounterCreate(BaseModel):
    patient_id: str
    reason: str


class EncounterResponse(BaseModel):
    encounter_id: str
    patient_id: str
    reason: str
    created_at: datetime

    model_config = ConfigDict(from_attributes=True)


class EncounterDetailResponse(BaseModel):
    patient: PatientResponse
    encounter: EncounterResponse
    transcript: str | None = None
    original_transcript: str | None = None
    english_transcript: str | None = None
    detected_language: str | None = None
    language_probability: float | None = None
    translated_to_english: bool = False
    stt_provider: str | None = None
    extracted_symptoms: ClinicalExtraction | None = None
    vitals: Vitals | None = None
    red_flags: list[RedFlag] = Field(default_factory=list)
    missing_questions: list[str] = Field(default_factory=list)
    sbar_summary: SBARSummaryResponse | None = None

    model_config = ConfigDict(from_attributes=True)
