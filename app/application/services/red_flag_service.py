from app.application.ports.repository_port import ClinicalRepositoryPort
from app.domain.models import RedFlag, Vitals
from app.domain.rules import evaluate_red_flags


class RedFlagService:
    def __init__(self, repository: ClinicalRepositoryPort) -> None:
        self.repository = repository

    def evaluate_and_store(self, encounter_id: str) -> list[RedFlag]:
        transcript = self.repository.get_transcript(encounter_id)
        vitals: Vitals | None = self.repository.get_vitals(encounter_id)
        flags = evaluate_red_flags(
            transcript_text=transcript.english_text if transcript else None,
            vitals=vitals,
        )
        return self.repository.save_red_flags(encounter_id, flags)
