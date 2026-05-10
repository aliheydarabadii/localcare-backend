from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, JSON, String, Text
from sqlalchemy.orm import Mapped, mapped_column

from app.domain.models import INTAKE_DISCLAIMER
from app.infrastructure.db.database import Base


def new_id() -> str:
    return str(uuid4())


def utc_now() -> datetime:
    return datetime.now(timezone.utc)


class PatientORM(Base):
    __tablename__ = "patients"

    patient_id: Mapped[str] = mapped_column(String, primary_key=True)
    full_name: Mapped[str] = mapped_column(String, nullable=False)
    age: Mapped[int] = mapped_column(Integer, nullable=False)
    sex: Mapped[str] = mapped_column(String, nullable=False)
    language: Mapped[str] = mapped_column(String, nullable=False, default="unknown")


class EncounterORM(Base):
    __tablename__ = "encounters"

    encounter_id: Mapped[str] = mapped_column(String, primary_key=True)
    patient_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("patients.patient_id"),
        nullable=False,
        index=True,
    )
    reason: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class TranscriptORM(Base):
    __tablename__ = "transcripts"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    original_transcript_text: Mapped[str] = mapped_column(Text, nullable=False)
    english_transcript_text: Mapped[str] = mapped_column(Text, nullable=False)
    detected_language: Mapped[str | None] = mapped_column(String, nullable=True)
    language_probability: Mapped[float | None] = mapped_column(Float, nullable=True)
    translated_to_english: Mapped[bool] = mapped_column(
        Boolean,
        nullable=False,
        default=False,
    )
    stt_provider: Mapped[str] = mapped_column(String, nullable=False, default="manual")
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class ExtractionORM(Base):
    __tablename__ = "clinical_extractions"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    chief_complaint: Mapped[str | None] = mapped_column(String, nullable=True)
    symptoms: Mapped[list[str]] = mapped_column(JSON, default=list)
    onset: Mapped[str | None] = mapped_column(String, nullable=True)
    severity: Mapped[str | None] = mapped_column(String, nullable=True)
    medications: Mapped[str | None] = mapped_column(String, nullable=True)
    allergies: Mapped[str | None] = mapped_column(String, nullable=True)
    missing_questions: Mapped[list[str]] = mapped_column(JSON, default=list)


class VitalsORM(Base):
    __tablename__ = "vitals"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    blood_pressure_systolic: Mapped[int | None] = mapped_column(Integer, nullable=True)
    blood_pressure_diastolic: Mapped[int | None] = mapped_column(Integer, nullable=True)
    heart_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    respiratory_rate: Mapped[int | None] = mapped_column(Integer, nullable=True)
    spo2: Mapped[int | None] = mapped_column(Integer, nullable=True)
    temperature_c: Mapped[float | None] = mapped_column(Float, nullable=True)
    pain_score: Mapped[int | None] = mapped_column(Integer, nullable=True)


class RedFlagORM(Base):
    __tablename__ = "red_flags"

    id: Mapped[str] = mapped_column(String, primary_key=True, default=new_id)
    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        nullable=False,
        index=True,
    )
    code: Mapped[str] = mapped_column(String, nullable=False)
    message: Mapped[str] = mapped_column(String, nullable=False)
    source: Mapped[str] = mapped_column(String, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class SummaryORM(Base):
    __tablename__ = "summaries"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    situation: Mapped[str] = mapped_column(Text, nullable=False)
    background: Mapped[str] = mapped_column(Text, nullable=False)
    assessment_data: Mapped[str] = mapped_column(Text, nullable=False)
    red_flag_highlights: Mapped[list[str]] = mapped_column(JSON, default=list)
    missing_information: Mapped[list[str]] = mapped_column(JSON, default=list)
    clinician_review_note: Mapped[str] = mapped_column(Text, nullable=False)
    disclaimer: Mapped[str] = mapped_column(Text, default=INTAKE_DISCLAIMER)


class TriageCategoryORM(Base):
    __tablename__ = "triage_categories"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    result: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)


class TriageBundlePredictionORM(Base):
    __tablename__ = "triage_bundle_predictions"

    encounter_id: Mapped[str] = mapped_column(
        String,
        ForeignKey("encounters.encounter_id"),
        primary_key=True,
    )
    result: Mapped[dict] = mapped_column(JSON, nullable=False)
    created_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
    updated_at: Mapped[datetime] = mapped_column(DateTime, default=utc_now)
