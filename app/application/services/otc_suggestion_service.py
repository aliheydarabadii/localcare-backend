from typing import Any

from app.application.ports.repository_port import ClinicalRepositoryPort
from app.core.config import Settings, get_settings
from app.domain.models import OTC_DISCLAIMER, OTCSuggestionResult
from app.infrastructure.llm.ollama_otc_llm import OllamaOTCLLM
from app.infrastructure.retrieval.dailymed_retriever import DailyMedRetriever


class OTCSuggestionService:
    def __init__(
        self,
        repository: ClinicalRepositoryPort,
        retriever: DailyMedRetriever,
        llm: OllamaOTCLLM,
        settings: Settings | None = None,
    ) -> None:
        self.repository = repository
        self.retriever = retriever
        self.llm = llm
        self.settings = settings or get_settings()

    def generate_for_encounter(self, encounter_id: str) -> OTCSuggestionResult:
        encounter = self.repository.get_encounter(encounter_id)
        if encounter is None:
            raise LookupError("Encounter not found")

        patient = self.repository.get_patient(encounter.patient_id)
        if patient is None:
            raise LookupError("Patient not found")

        extraction = self.repository.get_extraction(encounter_id)
        if extraction is None:
            raise LookupError("Clinical extraction not found for encounter")

        vitals = self.repository.get_vitals(encounter_id)
        transcript = self.repository.get_transcript(encounter_id)
        query = self._build_query(patient, extraction, vitals, transcript)
        sources = self.retriever.retrieve(query, self.settings.DAILYMED_TOP_K)
        if not sources:
            return OTCSuggestionResult(
                query=query,
                suggestions=[],
                sources=[],
                model_name=self.llm.model_name,
                disclaimer=OTC_DISCLAIMER,
            )

        patient_context = {
            "age": patient.age,
            "sex": str(patient.sex),
            "language": patient.language,
            "reason": encounter.reason,
            "chief_complaint": extraction.chief_complaint,
            "symptoms": extraction.symptoms,
            "onset": extraction.onset,
            "severity": extraction.severity,
            "medications": extraction.medications,
            "allergies": extraction.allergies,
            "vitals": vitals.model_dump() if vitals else None,
            "transcript": transcript.english_text if transcript else None,
        }
        return self.llm.generate_suggestions(query, patient_context, sources)

    def _build_query(self, patient: Any, extraction: Any, vitals: Any, transcript: Any) -> str:
        parts: list[str] = []
        if extraction.chief_complaint:
            parts.append(extraction.chief_complaint)
        parts.extend(extraction.symptoms or [])
        if extraction.onset:
            parts.append(f"onset {extraction.onset}")
        if extraction.severity:
            parts.append(f"severity {extraction.severity}")
        if extraction.medications:
            parts.append(f"medications {extraction.medications}")
        if extraction.allergies:
            parts.append(f"allergies {extraction.allergies}")
        parts.append(f"age {patient.age}")
        parts.append(f"sex {patient.sex}")
        if vitals:
            if vitals.temperature_c is not None:
                parts.append(f"temperature {vitals.temperature_c}")
            if vitals.pain_score is not None:
                parts.append(f"pain score {vitals.pain_score}")
        if transcript and transcript.english_text:
            parts.append(transcript.english_text)
        return " ".join(part for part in parts if part).strip()
