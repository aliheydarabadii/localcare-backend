from app.application.ports.repository_port import ClinicalRepositoryPort
from app.domain.models import (
    ClinicalExtraction,
    Encounter,
    INTAKE_DISCLAIMER,
    Patient,
    RedFlag,
    SBARSummary,
    Vitals,
)


class SummaryService:
    def __init__(self, repository: ClinicalRepositoryPort) -> None:
        self.repository = repository

    def generate_and_store(self, encounter_id: str) -> SBARSummary:
        encounter = self.repository.get_encounter(encounter_id)
        if encounter is None:
            raise LookupError("Encounter not found")

        patient = self.repository.get_patient(encounter.patient_id)
        if patient is None:
            raise LookupError("Patient not found")

        extraction = self.repository.get_extraction(encounter_id)
        vitals = self.repository.get_vitals(encounter_id)
        red_flags = self.repository.list_red_flags(encounter_id)

        summary = self._build_summary(
            patient=patient,
            encounter=encounter,
            extraction=extraction,
            vitals=vitals,
            red_flags=red_flags,
        )
        return self.repository.save_summary(encounter_id, summary)

    def _build_summary(
        self,
        patient: Patient,
        encounter: Encounter,
        extraction: ClinicalExtraction | None,
        vitals: Vitals | None,
        red_flags: list[RedFlag],
    ) -> SBARSummary:
        chief_complaint = (
            extraction.chief_complaint
            if extraction and extraction.chief_complaint
            else "not specified"
        )
        symptoms = extraction.symptoms if extraction else []
        missing_questions = extraction.missing_questions if extraction else []
        red_flag_messages = [flag.message for flag in red_flags]

        situation = (
            f"Patient presents for {encounter.reason}. "
            f"Chief complaint: {chief_complaint}."
        )
        background = (
            f"{patient.age}-year-old {patient.sex} patient. "
            f"Preferred language: {patient.language}."
        )
        assessment_data = self._format_assessment_data(symptoms, extraction, vitals)

        return SBARSummary(
            situation=situation,
            background=background,
            assessment_data=assessment_data,
            red_flag_highlights=red_flag_messages
            or ["No rule-based red flags detected."],
            missing_information=missing_questions or ["No missing questions generated."],
            clinician_review_note=(
                "Clinician should review the transcript, extracted intake fields, "
                "vitals, rule-based red flags, and missing information before making "
                "clinical decisions."
            ),
            disclaimer=INTAKE_DISCLAIMER,
        )

    def _format_assessment_data(
        self,
        symptoms: list[str],
        extraction: ClinicalExtraction | None,
        vitals: Vitals | None,
    ) -> str:
        symptom_text = ", ".join(symptoms) if symptoms else "none extracted"
        onset = extraction.onset if extraction and extraction.onset else "not provided"
        severity = (
            extraction.severity if extraction and extraction.severity else "not provided"
        )
        medications = (
            extraction.medications
            if extraction and extraction.medications
            else "not provided"
        )
        allergies = (
            extraction.allergies if extraction and extraction.allergies else "not provided"
        )
        vitals_text = self._format_vitals(vitals)
        return (
            f"Symptoms: {symptom_text}. Onset: {onset}. Severity: {severity}. "
            f"Medications: {medications}. Allergies: {allergies}. "
            f"Vitals: {vitals_text}."
        )

    def _format_vitals(self, vitals: Vitals | None) -> str:
        if vitals is None:
            return "not entered"

        parts: list[str] = []
        if (
            vitals.blood_pressure_systolic is not None
            and vitals.blood_pressure_diastolic is not None
        ):
            parts.append(
                "BP "
                f"{vitals.blood_pressure_systolic}/"
                f"{vitals.blood_pressure_diastolic} mmHg"
            )
        if vitals.heart_rate is not None:
            parts.append(f"HR {vitals.heart_rate} bpm")
        if vitals.respiratory_rate is not None:
            parts.append(f"RR {vitals.respiratory_rate}/min")
        if vitals.spo2 is not None:
            parts.append(f"SpO2 {vitals.spo2}%")
        if vitals.temperature_c is not None:
            parts.append(f"Temp {vitals.temperature_c:.1f} C")
        if vitals.pain_score is not None:
            parts.append(f"Pain {vitals.pain_score}/10")
        return ", ".join(parts) if parts else "not entered"
