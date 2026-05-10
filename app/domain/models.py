from datetime import datetime, timezone
from uuid import uuid4

from pydantic import BaseModel, ConfigDict, Field

from app.domain.value_objects import LanguageCode, Sex


INTAKE_DISCLAIMER = (
    "This is an intake summary, not a diagnosis. "
    "A licensed clinician must review the information."
)

OTC_DISCLAIMER = (
    "This is an OTC suggestion draft for clinician review, not a diagnosis or "
    "treatment recommendation. DailyMed excerpts may be incomplete."
)


def new_id() -> str:
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class Patient(BaseModel):
    patient_id: str = Field(default_factory=new_id)
    full_name: str
    age: int = Field(ge=0)
    sex: Sex
    language: LanguageCode = "unknown"


class Encounter(BaseModel):
    encounter_id: str = Field(default_factory=new_id)
    patient_id: str
    reason: str
    created_at: datetime = Field(default_factory=utc_now)


class Vitals(BaseModel):
    blood_pressure_systolic: int | None = Field(default=None, ge=0)
    blood_pressure_diastolic: int | None = Field(default=None, ge=0)
    heart_rate: int | None = Field(default=None, ge=0)
    respiratory_rate: int | None = Field(default=None, ge=0)
    spo2: int | None = Field(default=None, ge=0, le=100)
    temperature_c: float | None = None
    pain_score: int | None = Field(default=None, ge=0, le=10)


class Transcript(BaseModel):
    encounter_id: str
    original_text: str
    english_text: str
    detected_language: str | None = None
    language_probability: float | None = None
    translated_to_english: bool = False
    stt_provider: str = "manual"
    created_at: datetime = Field(default_factory=utc_now)


class ClinicalExtraction(BaseModel):
    chief_complaint: str | None = None
    symptoms: list[str] = Field(default_factory=list)
    onset: str | None = None
    severity: str | None = None
    medications: str | None = None
    allergies: str | None = None
    missing_questions: list[str] = Field(default_factory=list)


class OTCSuggestion(BaseModel):
    name: str
    rationale: str
    key_warnings: list[str] = Field(default_factory=list)
    source_titles: list[str] = Field(default_factory=list)


class OTCSuggestionResult(BaseModel):
    query: str
    suggestions: list[OTCSuggestion] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    model_name: str
    disclaimer: str = OTC_DISCLAIMER


class RedFlag(BaseModel):
    code: str
    message: str
    source: str


class SBARSummary(BaseModel):
    situation: str
    background: str
    assessment_data: str
    red_flag_highlights: list[str] = Field(default_factory=list)
    missing_information: list[str] = Field(default_factory=list)
    clinician_review_note: str
    disclaimer: str = INTAKE_DISCLAIMER

    model_config = ConfigDict(from_attributes=True)
