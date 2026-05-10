from typing import Protocol

from app.domain.models import (
    ClinicalExtraction,
    Encounter,
    Patient,
    RedFlag,
    SBARSummary,
    Transcript,
    Vitals,
)


class ClinicalRepositoryPort(Protocol):
    def create_patient(self, patient: Patient) -> Patient:
        ...

    def get_patient(self, patient_id: str) -> Patient | None:
        ...

    def create_encounter(self, encounter: Encounter) -> Encounter:
        ...

    def get_encounter(self, encounter_id: str) -> Encounter | None:
        ...

    def save_transcript(self, transcript: Transcript) -> Transcript:
        ...

    def get_transcript(self, encounter_id: str) -> Transcript | None:
        ...

    def save_extraction(
        self,
        encounter_id: str,
        extraction: ClinicalExtraction,
    ) -> ClinicalExtraction:
        ...

    def get_extraction(self, encounter_id: str) -> ClinicalExtraction | None:
        ...

    def save_vitals(self, encounter_id: str, vitals: Vitals) -> Vitals:
        ...

    def get_vitals(self, encounter_id: str) -> Vitals | None:
        ...

    def save_red_flags(self, encounter_id: str, flags: list[RedFlag]) -> list[RedFlag]:
        ...

    def list_red_flags(self, encounter_id: str) -> list[RedFlag]:
        ...

    def save_summary(self, encounter_id: str, summary: SBARSummary) -> SBARSummary:
        ...

    def get_summary(self, encounter_id: str) -> SBARSummary | None:
        ...

    def save_triage_category(
        self,
        encounter_id: str,
        result: dict,
    ) -> dict:
        ...

    def get_triage_category(self, encounter_id: str) -> dict | None:
        ...

    def save_triage_bundle_prediction(
        self,
        encounter_id: str,
        result: dict,
    ) -> dict:
        ...

    def get_triage_bundle_prediction(self, encounter_id: str) -> dict | None:
        ...
