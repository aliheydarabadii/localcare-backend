from collections.abc import Sequence

from app.application.ports.llm_port import BundleTextFields, LLMPort
from app.application.triage_categories import (
    generate_bundle_clinical_note,
    normalize_chief_complaint_category,
)
from app.domain.models import ClinicalExtraction


class MockClinicalLLM(LLMPort):
    symptom_keywords: dict[str, list[str]] = {
        "dizziness": ["dizzy", "dizziness", "lightheaded"],
        "palpitations": [
            "fast heartbeat",
            "heart beating fast",
            "heart is beating fast",
            "palpitations",
            "racing heart",
            "heart racing",
        ],
        "shortness of breath": [
            "shortness of breath",
            "short of breath",
            "difficulty breathing",
            "breathless",
        ],
        "chest pain": ["chest pain", "chest pressure", "pain in my chest"],
        "fever": ["fever", "feverish", "high temperature"],
        "bleeding": ["bleeding", "blood loss"],
        "fainting or loss of consciousness": [
            "fainting",
            "fainted",
            "passed out",
            "loss of consciousness",
            "lost consciousness",
            "syncope",
        ],
        "back injury": [
            "back is broken",
            "broken back",
            "back injury",
            "hurt my back",
            "injured my back",
            "back pain",
            "spine",
            "spinal",
        ],
        "fall injury": [
            "fell down",
            "fell",
            "fall",
            "fallen",
            "stairs",
            "slipped",
            "tripped",
        ],
    }

    def extract_clinical_intake(self, transcript: str) -> ClinicalExtraction:
        normalized = transcript.lower()
        symptoms = [
            symptom
            for symptom, keywords in self.symptom_keywords.items()
            if any(keyword in normalized for keyword in keywords)
        ]

        return ClinicalExtraction(
            chief_complaint=symptoms[0] if symptoms else None,
            symptoms=symptoms,
            onset=self._extract_onset(normalized),
            severity=self._extract_severity(normalized),
            medications=self._extract_medications(normalized),
            allergies=self._extract_allergies(normalized),
            missing_questions=self._missing_questions(symptoms, normalized),
        )

    def extract_bundle_text_fields(
        self,
        transcript: str,
        allowed_chief_complaints: Sequence[str] | None = None,
    ) -> BundleTextFields:
        extraction = self.extract_clinical_intake(transcript)
        chief_complaint = extraction.chief_complaint
        if allowed_chief_complaints and chief_complaint:
            chief_complaint = normalize_chief_complaint_category(
                chief_complaint,
                allowed_chief_complaints,
                allow_none=True,
            )
        return BundleTextFields(
            chief_complaint=chief_complaint,
            clinical_notes=(
                generate_bundle_clinical_note(chief_complaint)
                if chief_complaint
                else transcript.strip()
            ),
        )

    def _extract_onset(self, text: str) -> str | None:
        onset_phrases = [
            "since this morning",
            "this morning",
            "today",
            "yesterday",
            "last night",
            "for two days",
            "for 2 days",
        ]
        for phrase in onset_phrases:
            if phrase in text:
                return phrase
        return None

    def _extract_severity(self, text: str) -> str | None:
        for phrase in ["very severe", "severe", "moderate", "mild"]:
            if phrase in text:
                return phrase
        return None

    def _extract_medications(self, text: str) -> str | None:
        if "no medication" in text or "not taking medication" in text:
            return "No medications reported"
        if "taking" in text and "medication" in text:
            return "Medication mentioned; details need clinician review"
        return None

    def _extract_allergies(self, text: str) -> str | None:
        if "no allergies" in text or "no known allergies" in text:
            return "No allergies reported"
        if "allergic" in text or "allergy" in text or "allergies" in text:
            return "Allergy mentioned; details need clinician review"
        return None

    def _missing_questions(self, symptoms: list[str], text: str) -> list[str]:
        missing: list[str] = []
        symptom_set = set(symptoms)

        if "chest pain" not in symptom_set:
            missing.append("Do you have chest pain?")
        if "shortness of breath" not in symptom_set:
            missing.append("Do you have shortness of breath?")
        if "fainting or loss of consciousness" not in symptom_set:
            missing.append("Did you faint or lose consciousness?")
        if self._extract_medications(text) is None:
            missing.append("Are you currently taking any medication?")
        if self._extract_allergies(text) is None:
            missing.append("Do you have any allergies?")

        return missing
