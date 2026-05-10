from app.application.ports.llm_port import LLMPort
from app.application.ports.repository_port import ClinicalRepositoryPort
from app.application.ports.stt_port import SpeechProcessingResult
from app.domain.models import ClinicalExtraction, Transcript


class TranscriptService:
    def __init__(self, repository: ClinicalRepositoryPort, llm: LLMPort) -> None:
        self.repository = repository
        self.llm = llm

    def submit_transcript(
        self,
        encounter_id: str,
        transcript_text: str,
    ) -> ClinicalExtraction:
        transcript = Transcript(
            encounter_id=encounter_id,
            original_text=transcript_text,
            english_text=transcript_text,
            detected_language="en",
            translated_to_english=False,
            stt_provider="manual",
        )
        self.repository.save_transcript(transcript)
        extraction = self.llm.extract_clinical_intake(transcript_text)
        return self.repository.save_extraction(encounter_id, extraction)

    def submit_speech_processing_result(
        self,
        encounter_id: str,
        speech_result: SpeechProcessingResult,
    ) -> ClinicalExtraction:
        transcript = Transcript(
            encounter_id=encounter_id,
            original_text=speech_result.original_text,
            english_text=speech_result.english_text,
            detected_language=speech_result.detected_language,
            language_probability=speech_result.language_probability,
            translated_to_english=speech_result.translated_to_english,
            stt_provider=speech_result.provider,
        )
        self.repository.save_transcript(transcript)
        extraction = self.llm.extract_clinical_intake(speech_result.english_text)
        return self.repository.save_extraction(encounter_id, extraction)
