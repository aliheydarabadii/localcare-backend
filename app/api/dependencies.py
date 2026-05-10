from collections.abc import Callable

from fastapi import Depends
from sqlalchemy.orm import Session

from app.application.ports.llm_port import LLMPort
from app.application.ports.repository_port import ClinicalRepositoryPort
from app.application.ports.stt_port import STTPort
from app.application.services.intake_service import IntakeService
from app.application.services.otc_suggestion_service import OTCSuggestionService
from app.core.config import get_settings
from app.infrastructure.db.database import get_db_session
from app.infrastructure.db.repositories import SQLiteClinicalRepository
from app.infrastructure.llm.mock_llm import MockClinicalLLM
from app.infrastructure.llm.ollama_clinical_llm import OllamaClinicalLLM
from app.infrastructure.llm.ollama_otc_llm import OllamaOTCLLM
from app.infrastructure.llm.triage_category_classifier import classify_text
from app.infrastructure.retrieval.dailymed_retriever import DailyMedRetriever
from app.infrastructure.ml.triage_bundle_predictor import TriageBundlePredictor
from app.infrastructure.stt.faster_whisper_stt import FasterWhisperSTT
from app.infrastructure.stt.mock_stt import MockSTT


def get_repository(
    session: Session = Depends(get_db_session),
) -> ClinicalRepositoryPort:
    return SQLiteClinicalRepository(session)


def get_llm() -> LLMPort:
    from app.core.config import get_settings

    settings = get_settings()
    if settings.LLM_PROVIDER == "mock":
        return MockClinicalLLM()
    if settings.LLM_PROVIDER == "ollama":
        return OllamaClinicalLLM(settings)
    raise ValueError(f"Unsupported LLM_PROVIDER: {settings.LLM_PROVIDER}")


def get_stt() -> STTPort:
    from app.core.config import get_settings

    settings = get_settings()
    if settings.STT_PROVIDER == "mock":
        return MockSTT()
    if settings.STT_PROVIDER == "faster_whisper":
        return FasterWhisperSTT(settings)
    raise ValueError(f"Unsupported STT_PROVIDER: {settings.STT_PROVIDER}")


def get_intake_service(
    repository: ClinicalRepositoryPort = Depends(get_repository),
    llm: LLMPort = Depends(get_llm),
    stt: STTPort = Depends(get_stt),
) -> IntakeService:
    return IntakeService(repository=repository, llm=llm, stt=stt)


def get_otc_service(
    repository: ClinicalRepositoryPort = Depends(get_repository),
) -> OTCSuggestionService:
    settings = get_settings()
    retriever = DailyMedRetriever(settings)
    llm = OllamaOTCLLM(settings)
    return OTCSuggestionService(
        repository=repository,
        retriever=retriever,
        llm=llm,
        settings=settings,
    )


def get_triage_classifier() -> Callable[[str], dict]:
    return classify_text


def get_triage_bundle_predictor() -> TriageBundlePredictor:
    from app.core.config import get_settings

    return TriageBundlePredictor(get_settings().TRIAGE_BUNDLE_PATH)
