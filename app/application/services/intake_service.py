from app.application.ports.llm_port import LLMPort
from app.application.ports.repository_port import ClinicalRepositoryPort
from app.application.ports.stt_port import SpeechProcessingResult, STTPort
from app.application.services.red_flag_service import RedFlagService
from app.application.services.summary_service import SummaryService
from app.application.services.transcript_service import TranscriptService
from app.domain.models import Encounter, Patient, SBARSummary, Vitals


class IntakeService:
    def __init__(
        self,
        repository: ClinicalRepositoryPort,
        llm: LLMPort,
        stt: STTPort,
    ) -> None:
        self.repository = repository
        self.stt = stt
        self.transcripts = TranscriptService(repository, llm)
        self.red_flags = RedFlagService(repository)
        self.summaries = SummaryService(repository)

    def create_patient(
        self,
        full_name: str,
        age: int,
        sex: str,
    ) -> Patient:
        patient = Patient(
            full_name=full_name,
            age=age,
            sex=sex,  # type: ignore[arg-type]
        )
        return self.repository.create_patient(patient)

    def create_encounter(self, patient_id: str, reason: str) -> Encounter:
        if self.repository.get_patient(patient_id) is None:
            raise LookupError("Patient not found")

        encounter = Encounter(patient_id=patient_id, reason=reason)
        return self.repository.create_encounter(encounter)

    def submit_transcript(self, encounter_id: str, transcript: str) -> dict:
        self._require_encounter(encounter_id)
        extraction = self.transcripts.submit_transcript(encounter_id, transcript)
        red_flags = self.red_flags.evaluate_and_store(encounter_id)
        return {
            "encounter_id": encounter_id,
            "transcript": transcript,
            "original_transcript": transcript,
            "english_transcript": transcript,
            "detected_language": "en",
            "translated_to_english": False,
            "clinical_extraction": extraction,
            "missing_questions": extraction.missing_questions,
            "red_flags": red_flags,
        }

    def process_audio(self, audio_path: str) -> SpeechProcessingResult:
        return self.stt.process_audio_to_english(audio_path)

    def submit_audio(self, encounter_id: str, audio_path: str) -> dict:
        self._require_encounter(encounter_id)
        speech_result = self.stt.process_audio_to_english(audio_path)
        extraction = self.transcripts.submit_speech_processing_result(
            encounter_id,
            speech_result,
        )
        red_flags = self.red_flags.evaluate_and_store(encounter_id)
        self.summaries.generate_and_store(encounter_id)
        return {
            "encounter_id": encounter_id,
            "original_transcript": speech_result.original_text,
            "english_transcript": speech_result.english_text,
            "detected_language": speech_result.detected_language,
            "language_probability": speech_result.language_probability,
            "translated_to_english": speech_result.translated_to_english,
            "original_segments": speech_result.original_segments,
            "english_segments": speech_result.english_segments,
            "clinical_extraction": extraction,
            "missing_questions": extraction.missing_questions,
            "red_flags": red_flags,
        }

    def submit_vitals(self, encounter_id: str, vitals: Vitals) -> dict:
        self._require_encounter(encounter_id)
        self.repository.save_vitals(encounter_id, vitals)
        red_flags = self.red_flags.evaluate_and_store(encounter_id)
        return {
            "encounter_id": encounter_id,
            "vitals": vitals,
            "red_flags": red_flags,
        }

    def generate_summary(self, encounter_id: str) -> SBARSummary:
        self._require_encounter(encounter_id)
        self.red_flags.evaluate_and_store(encounter_id)
        return self.summaries.generate_and_store(encounter_id)

    def get_full_encounter(self, encounter_id: str) -> dict:
        encounter = self._require_encounter(encounter_id)
        patient = self.repository.get_patient(encounter.patient_id)
        if patient is None:
            raise LookupError("Patient not found")

        transcript = self.repository.get_transcript(encounter_id)
        extraction = self.repository.get_extraction(encounter_id)
        vitals = self.repository.get_vitals(encounter_id)
        red_flags = self.repository.list_red_flags(encounter_id)
        summary = self.repository.get_summary(encounter_id)

        return {
            "patient": patient,
            "encounter": encounter,
            "transcript": transcript.english_text if transcript else None,
            "original_transcript": transcript.original_text if transcript else None,
            "english_transcript": transcript.english_text if transcript else None,
            "detected_language": transcript.detected_language if transcript else None,
            "language_probability": (
                transcript.language_probability if transcript else None
            ),
            "translated_to_english": (
                transcript.translated_to_english if transcript else False
            ),
            "stt_provider": transcript.stt_provider if transcript else None,
            "extracted_symptoms": extraction,
            "vitals": vitals,
            "red_flags": red_flags,
            "missing_questions": extraction.missing_questions if extraction else [],
            "sbar_summary": summary,
        }

    def _require_encounter(self, encounter_id: str) -> Encounter:
        encounter = self.repository.get_encounter(encounter_id)
        if encounter is None:
            raise LookupError("Encounter not found")
        return encounter
