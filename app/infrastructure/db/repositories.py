from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.application.ports.repository_port import ClinicalRepositoryPort
from app.domain.models import (
    ClinicalExtraction,
    Encounter,
    Patient,
    RedFlag,
    SBARSummary,
    Transcript,
    Vitals,
)
from app.infrastructure.db.models import (
    EncounterORM,
    ExtractionORM,
    PatientORM,
    RedFlagORM,
    SummaryORM,
    TriageBundlePredictionORM,
    TriageCategoryORM,
    TranscriptORM,
    VitalsORM,
    utc_now,
)


class SQLiteClinicalRepository(ClinicalRepositoryPort):
    def __init__(self, session: Session) -> None:
        self.session = session

    def create_patient(self, patient: Patient) -> Patient:
        orm = PatientORM(
            patient_id=patient.patient_id,
            full_name=patient.full_name,
            age=patient.age,
            sex=patient.sex,
            language=patient.language,
        )
        self.session.add(orm)
        self.session.commit()
        return patient

    def get_patient(self, patient_id: str) -> Patient | None:
        orm = self.session.get(PatientORM, patient_id)
        if orm is None:
            return None
        return Patient(
            patient_id=orm.patient_id,
            full_name=orm.full_name,
            age=orm.age,
            sex=orm.sex,  # type: ignore[arg-type]
            language=orm.language,
        )

    def create_encounter(self, encounter: Encounter) -> Encounter:
        orm = EncounterORM(
            encounter_id=encounter.encounter_id,
            patient_id=encounter.patient_id,
            reason=encounter.reason,
            created_at=encounter.created_at,
        )
        self.session.add(orm)
        self.session.commit()
        return encounter

    def get_encounter(self, encounter_id: str) -> Encounter | None:
        orm = self.session.get(EncounterORM, encounter_id)
        if orm is None:
            return None
        return Encounter(
            encounter_id=orm.encounter_id,
            patient_id=orm.patient_id,
            reason=orm.reason,
            created_at=orm.created_at,
        )

    def save_transcript(self, transcript: Transcript) -> Transcript:
        orm = self.session.get(TranscriptORM, transcript.encounter_id)
        if orm is None:
            orm = TranscriptORM(
                encounter_id=transcript.encounter_id,
                original_transcript_text=transcript.original_text,
                english_transcript_text=transcript.english_text,
                detected_language=transcript.detected_language,
                language_probability=transcript.language_probability,
                translated_to_english=transcript.translated_to_english,
                stt_provider=transcript.stt_provider,
                created_at=transcript.created_at,
            )
            self.session.add(orm)
        else:
            orm.original_transcript_text = transcript.original_text
            orm.english_transcript_text = transcript.english_text
            orm.detected_language = transcript.detected_language
            orm.language_probability = transcript.language_probability
            orm.translated_to_english = transcript.translated_to_english
            orm.stt_provider = transcript.stt_provider
            orm.created_at = transcript.created_at
        self.session.commit()
        return transcript

    def get_transcript(self, encounter_id: str) -> Transcript | None:
        orm = self.session.get(TranscriptORM, encounter_id)
        if orm is None:
            return None
        return Transcript(
            encounter_id=orm.encounter_id,
            original_text=orm.original_transcript_text,
            english_text=orm.english_transcript_text,
            detected_language=orm.detected_language,
            language_probability=orm.language_probability,
            translated_to_english=bool(orm.translated_to_english),
            stt_provider=orm.stt_provider,
            created_at=orm.created_at,
        )

    def save_extraction(
        self,
        encounter_id: str,
        extraction: ClinicalExtraction,
    ) -> ClinicalExtraction:
        orm = self.session.get(ExtractionORM, encounter_id)
        values = extraction.model_dump()
        if orm is None:
            orm = ExtractionORM(encounter_id=encounter_id, **values)
            self.session.add(orm)
        else:
            for key, value in values.items():
                setattr(orm, key, value)
        self.session.commit()
        return extraction

    def get_extraction(self, encounter_id: str) -> ClinicalExtraction | None:
        orm = self.session.get(ExtractionORM, encounter_id)
        if orm is None:
            return None
        return ClinicalExtraction(
            chief_complaint=orm.chief_complaint,
            symptoms=orm.symptoms or [],
            onset=orm.onset,
            severity=orm.severity,
            medications=orm.medications,
            allergies=orm.allergies,
            missing_questions=orm.missing_questions or [],
        )

    def save_vitals(self, encounter_id: str, vitals: Vitals) -> Vitals:
        orm = self.session.get(VitalsORM, encounter_id)
        values = vitals.model_dump()
        if orm is None:
            orm = VitalsORM(encounter_id=encounter_id, **values)
            self.session.add(orm)
        else:
            for key, value in values.items():
                setattr(orm, key, value)
        self.session.commit()
        return vitals

    def get_vitals(self, encounter_id: str) -> Vitals | None:
        orm = self.session.get(VitalsORM, encounter_id)
        if orm is None:
            return None
        return Vitals(
            blood_pressure_systolic=orm.blood_pressure_systolic,
            blood_pressure_diastolic=orm.blood_pressure_diastolic,
            heart_rate=orm.heart_rate,
            respiratory_rate=orm.respiratory_rate,
            spo2=orm.spo2,
            temperature_c=orm.temperature_c,
            pain_score=orm.pain_score,
        )

    def save_red_flags(self, encounter_id: str, flags: list[RedFlag]) -> list[RedFlag]:
        self.session.execute(
            delete(RedFlagORM).where(RedFlagORM.encounter_id == encounter_id)
        )
        for flag in flags:
            self.session.add(
                RedFlagORM(
                    encounter_id=encounter_id,
                    code=flag.code,
                    message=flag.message,
                    source=flag.source,
                )
            )
        self.session.commit()
        return flags

    def list_red_flags(self, encounter_id: str) -> list[RedFlag]:
        rows = self.session.scalars(
            select(RedFlagORM)
            .where(RedFlagORM.encounter_id == encounter_id)
            .order_by(RedFlagORM.created_at.asc())
        ).all()
        return [
            RedFlag(code=row.code, message=row.message, source=row.source)
            for row in rows
        ]

    def save_summary(self, encounter_id: str, summary: SBARSummary) -> SBARSummary:
        orm = self.session.get(SummaryORM, encounter_id)
        values = summary.model_dump()
        if orm is None:
            orm = SummaryORM(encounter_id=encounter_id, **values)
            self.session.add(orm)
        else:
            for key, value in values.items():
                setattr(orm, key, value)
        self.session.commit()
        return summary

    def get_summary(self, encounter_id: str) -> SBARSummary | None:
        orm = self.session.get(SummaryORM, encounter_id)
        if orm is None:
            return None
        return SBARSummary(
            situation=orm.situation,
            background=orm.background,
            assessment_data=orm.assessment_data,
            red_flag_highlights=orm.red_flag_highlights or [],
            missing_information=orm.missing_information or [],
            clinician_review_note=orm.clinician_review_note,
            disclaimer=orm.disclaimer,
        )

    def save_triage_category(self, encounter_id: str, result: dict) -> dict:
        orm = self.session.get(TriageCategoryORM, encounter_id)
        if orm is None:
            orm = TriageCategoryORM(encounter_id=encounter_id, result=result)
            self.session.add(orm)
        else:
            orm.result = result
            orm.updated_at = utc_now()
        self.session.commit()
        return result

    def get_triage_category(self, encounter_id: str) -> dict | None:
        orm = self.session.get(TriageCategoryORM, encounter_id)
        if orm is None:
            return None
        return dict(orm.result)

    def save_triage_bundle_prediction(
        self,
        encounter_id: str,
        result: dict,
    ) -> dict:
        orm = self.session.get(TriageBundlePredictionORM, encounter_id)
        if orm is None:
            orm = TriageBundlePredictionORM(encounter_id=encounter_id, result=result)
            self.session.add(orm)
        else:
            orm.result = result
            orm.updated_at = utc_now()
        self.session.commit()
        return result

    def get_triage_bundle_prediction(self, encounter_id: str) -> dict | None:
        orm = self.session.get(TriageBundlePredictionORM, encounter_id)
        if orm is None:
            return None
        return dict(orm.result)
