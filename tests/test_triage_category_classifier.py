from collections.abc import Generator
import inspect

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_db_session, get_llm, get_stt, get_triage_classifier
from app.application.ports.stt_port import SpeechProcessingResult, TranscriptionSegment
from app.infrastructure.db.database import Base
from app.infrastructure.db.models import (  # noqa: F401
    EncounterORM,
    ExtractionORM,
    PatientORM,
    RedFlagORM,
    SummaryORM,
    TranscriptORM,
    TriageCategoryORM,
    VitalsORM,
)
from app.infrastructure.llm import triage_category_classifier as classifier_module
from app.infrastructure.llm.mock_llm import MockClinicalLLM
from app.infrastructure.llm.triage_category_classifier import (
    DISCLAIMER,
    classify_text,
    normalize_category,
)
from app.infrastructure.stt.mock_stt import MockSTT
from app.main import create_app


@pytest.fixture
def client() -> Generator[TestClient, None, None]:
    engine = create_engine(
        "sqlite://",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    TestingSessionLocal = sessionmaker(
        bind=engine,
        autoflush=False,
        expire_on_commit=False,
    )
    Base.metadata.create_all(bind=engine)

    def override_db_session() -> Generator[Session, None, None]:
        session = TestingSessionLocal()
        try:
            yield session
        finally:
            session.close()

    test_app = create_app(init_database=False)
    test_app.dependency_overrides[get_db_session] = override_db_session
    test_app.dependency_overrides[get_llm] = lambda: MockClinicalLLM()
    test_app.dependency_overrides[get_stt] = lambda: MockSTT()

    with TestClient(test_app) as test_client:
        yield test_client

    test_app.dependency_overrides.clear()


def test_classify_text_accepts_only_text() -> None:
    signature = inspect.signature(classify_text)

    assert list(signature.parameters) == ["text"]


def test_classify_text_returns_required_fields(monkeypatch) -> None:
    monkeypatch.setattr(
        classifier_module,
        "call_ollama_model",
        lambda prompt: '{"category": "Severe shortness of breath"}',
    )

    result = classify_text(
        "I feel dizzy and my heart is beating fast. I also feel short of breath."
    )

    assert result == {
        "category": "Severe shortness of breath",
        "acuity": "emergent",
        "clinical_note": (
            "Patient c/o Severe shortness of breath. Patient in moderate distress. "
            "Rapid assessment indicates emergent condition. Vital signs concerning."
        ),
        "model_name": "medgemma:4b",
        "disclaimer": DISCLAIMER,
    }


def test_normalize_category_maps_sob() -> None:
    assert normalize_category("sob") == "Severe shortness of breath"


def test_normalize_category_maps_refill() -> None:
    assert normalize_category("refill") == "Prescription refill"


def test_invalid_categories_raise_value_error(monkeypatch) -> None:
    monkeypatch.setattr(
        classifier_module,
        "call_ollama_model",
        lambda prompt: '{"category": "Made up category"}',
    )

    with pytest.raises(ValueError, match="Invalid triage category"):
        classify_text("I have a symptom.")


def test_triage_category_endpoint_accepts_only_text(client: TestClient) -> None:
    client.app.dependency_overrides[get_triage_classifier] = lambda: lambda text: {
        "category": "Prescription refill",
        "acuity": "routine",
        "clinical_note": "Patient request categorized as Prescription refill.",
        "model_name": "medgemma:4b",
        "disclaimer": DISCLAIMER,
    }

    response = client.post(
        "/triage/category",
        json={"text": "I need a refill."},
    )

    assert response.status_code == 200
    assert response.json()["category"] == "Prescription refill"


def test_triage_category_endpoint_does_not_accept_language(
    client: TestClient,
) -> None:
    response = client.post(
        "/triage/category",
        json={"text": "I need a refill.", "language": "en"},
    )

    assert response.status_code == 422


def test_encounter_triage_passes_only_english_transcript_to_classifier(
    client: TestClient,
) -> None:
    captured: dict[str, str] = {}

    def spy_classifier(text: str) -> dict:
        captured["text"] = text
        return {
            "category": "Chest pain",
            "acuity": "emergent",
            "clinical_note": "Patient c/o Chest pain.",
            "model_name": "medgemma:4b",
            "disclaimer": DISCLAIMER,
        }

    speech_result = SpeechProcessingResult(
        original_text="Ho dolore al petto.",
        english_text="I have chest pain.",
        detected_language="it",
        language_probability=0.99,
        original_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text="Ho dolore al petto.")
        ],
        english_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text="I have chest pain.")
        ],
        translated_to_english=True,
        provider="faster_whisper",
    )
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(result=speech_result)
    client.app.dependency_overrides[get_triage_classifier] = lambda: spy_classifier

    patient_id = client.post(
        "/patients",
        json={"full_name": "Demo Patient", "age": 72, "sex": "female"},
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]
    client.post(
        f"/intake/{encounter_id}/audio",
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    response = client.post(f"/triage/{encounter_id}/category")

    assert response.status_code == 200
    assert captured["text"] == "I have chest pain."
    assert response.json()["category"] == "Chest pain"
