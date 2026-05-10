from collections.abc import Generator

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import get_db_session, get_llm, get_stt
from app.application.ports.stt_port import SpeechProcessingResult, TranscriptionSegment
from app.domain.models import INTAKE_DISCLAIMER
from app.infrastructure.db.database import Base
from app.infrastructure.db.models import (  # noqa: F401
    EncounterORM,
    ExtractionORM,
    PatientORM,
    RedFlagORM,
    SummaryORM,
    TranscriptORM,
    VitalsORM,
)
from app.infrastructure.llm.mock_llm import MockClinicalLLM
from app.infrastructure.stt.mock_stt import MockSTT
from app.main import create_app


def make_speech_result(
    original_text: str,
    english_text: str,
    detected_language: str,
    translated_to_english: bool,
) -> SpeechProcessingResult:
    return SpeechProcessingResult(
        original_text=original_text,
        english_text=english_text,
        detected_language=detected_language,
        language_probability=0.99,
        original_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text=original_text)
        ],
        english_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text=english_text)
        ],
        translated_to_english=translated_to_english,
        provider="faster_whisper",
    )


def test_mock_transcript_extraction() -> None:
    extraction = MockClinicalLLM().extract_clinical_intake(
        "I feel dizzy and my heart is beating fast since this morning. "
        "I also feel short of breath."
    )

    assert extraction.chief_complaint == "dizziness"
    assert extraction.onset == "since this morning"
    assert "dizziness" in extraction.symptoms
    assert "palpitations" in extraction.symptoms
    assert "shortness of breath" in extraction.symptoms
    assert "Do you have chest pain?" in extraction.missing_questions
    assert "Are you currently taking any medication?" in extraction.missing_questions


def test_mock_transcript_extraction_handles_fall_and_back_injury() -> None:
    extraction = MockClinicalLLM().extract_clinical_intake(
        "I fell down the stairs of my house and I think my back is broken."
    )

    assert extraction.chief_complaint == "back injury"
    assert "back injury" in extraction.symptoms
    assert "fall injury" in extraction.symptoms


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


def test_full_intake_flow_with_summary(client: TestClient) -> None:
    patient_response = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    )
    assert patient_response.status_code == 201
    patient_id = patient_response.json()["patient_id"]

    encounter_response = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    )
    assert encounter_response.status_code == 201
    encounter_id = encounter_response.json()["encounter_id"]

    transcript_response = client.post(
        f"/intake/{encounter_id}/transcript",
        json={
            "transcript": (
                "I feel dizzy and my heart is beating fast since this morning. "
                "I also feel short of breath."
            )
        },
    )
    assert transcript_response.status_code == 200
    transcript_data = transcript_response.json()
    assert "dizziness" in transcript_data["clinical_extraction"]["symptoms"]
    assert "palpitations" in transcript_data["clinical_extraction"]["symptoms"]
    assert "shortness of breath" in transcript_data["clinical_extraction"]["symptoms"]

    vitals_response = client.post(
        f"/intake/{encounter_id}/vitals",
        json={
            "blood_pressure_systolic": 150,
            "blood_pressure_diastolic": 95,
            "heart_rate": 118,
            "spo2": 94,
            "temperature_c": 37.9,
        },
    )
    assert vitals_response.status_code == 200
    red_flag_messages = {
        flag["message"] for flag in vitals_response.json()["red_flags"]
    }
    assert "Shortness of breath reported by patient" in red_flag_messages
    assert "Elevated heart rate entered: 118 bpm" in red_flag_messages
    assert "Low oxygen saturation entered: 94%" in red_flag_messages

    summary_response = client.post(f"/intake/{encounter_id}/summary")
    assert summary_response.status_code == 200
    summary_data = summary_response.json()
    assert summary_data["disclaimer"] == INTAKE_DISCLAIMER
    assert "Patient presents for spoken symptom intake." in summary_data["situation"]
    assert "Elevated heart rate entered: 118 bpm" in summary_data[
        "red_flag_highlights"
    ]

    encounter_detail_response = client.get(f"/encounters/{encounter_id}")
    assert encounter_detail_response.status_code == 200
    detail = encounter_detail_response.json()
    assert detail["patient"]["patient_id"] == patient_id
    assert detail["encounter"]["encounter_id"] == encounter_id
    assert detail["transcript"].startswith("I feel dizzy")
    assert detail["original_transcript"].startswith("I feel dizzy")
    assert detail["english_transcript"].startswith("I feel dizzy")
    assert detail["detected_language"] == "en"
    assert detail["translated_to_english"] is False
    assert detail["vitals"]["heart_rate"] == 118
    assert detail["sbar_summary"]["disclaimer"] == INTAKE_DISCLAIMER


def test_stt_transcribe_returns_original_and_english_transcripts(
    client: TestClient,
) -> None:
    response = client.post(
        "/stt/transcribe",
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["original_text"] == "Mi gira la testa e il cuore batte forte."
    assert data["english_text"] == "I feel dizzy and my heart is beating fast."
    assert data["detected_language"] == "it"
    assert data["language_probability"] == 0.99
    assert data["translated_to_english"] is True
    assert data["provider"] == "faster_whisper"
    assert data["original_segments"] == [
        {
            "start": 0.0,
            "end": 4.0,
            "text": "Mi gira la testa e il cuore batte forte.",
        }
    ]
    assert data["english_segments"] == [
        {
            "start": 0.0,
            "end": 4.0,
            "text": "I feel dizzy and my heart is beating fast.",
        }
    ]


def test_non_english_audio_stores_original_and_english_transcripts(
    client: TestClient,
) -> None:
    patient_id = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]

    response = client.post(
        f"/intake/{encounter_id}/audio",
        files={"file": ("patient_audio.webm", b"fake-audio", "audio/webm")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["encounter_id"] == encounter_id
    assert data["original_transcript"] == "Mi gira la testa e il cuore batte forte."
    assert data["english_transcript"] == "I feel dizzy and my heart is beating fast."
    assert data["detected_language"] == "it"
    assert data["language_probability"] == 0.99
    assert data["translated_to_english"] is True
    assert "dizziness" in data["clinical_extraction"]["symptoms"]
    assert "palpitations" in data["clinical_extraction"]["symptoms"]
    assert "Do you have shortness of breath?" in data["missing_questions"]

    detail = client.get(f"/encounters/{encounter_id}").json()
    assert detail["original_transcript"] == "Mi gira la testa e il cuore batte forte."
    assert detail["english_transcript"] == "I feel dizzy and my heart is beating fast."
    assert detail["transcript"] == "I feel dizzy and my heart is beating fast."
    assert detail["detected_language"] == "it"
    assert detail["language_probability"] == 0.99
    assert detail["translated_to_english"] is True
    assert detail["stt_provider"] == "faster_whisper"
    assert detail["sbar_summary"]["assessment_data"].startswith(
        "Symptoms: dizziness, palpitations."
    )


def test_english_transcript_is_used_for_clinical_extraction(
    client: TestClient,
) -> None:
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(
        result=make_speech_result(
            original_text="Ho dolore al petto.",
            english_text="I have chest pain.",
            detected_language="it",
            translated_to_english=True,
        )
    )
    patient_id = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]

    response = client.post(
        f"/intake/{encounter_id}/audio",
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["clinical_extraction"]["chief_complaint"] == "chest pain"
    assert "chest pain" in data["clinical_extraction"]["symptoms"]


def test_english_transcript_is_used_for_red_flag_rules(
    client: TestClient,
) -> None:
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(
        result=make_speech_result(
            original_text="Mi manca il respiro.",
            english_text="I feel short of breath.",
            detected_language="it",
            translated_to_english=True,
        )
    )
    patient_id = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]

    response = client.post(
        f"/intake/{encounter_id}/audio",
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    red_flag_messages = {flag["message"] for flag in response.json()["red_flags"]}
    assert "Shortness of breath reported by patient" in red_flag_messages


def test_english_audio_does_not_trigger_translation(client: TestClient) -> None:
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(
        result=make_speech_result(
            original_text="I feel dizzy.",
            english_text="I feel dizzy.",
            detected_language="en",
            translated_to_english=False,
        )
    )
    patient_id = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]

    response = client.post(
        f"/intake/{encounter_id}/audio",
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    data = response.json()
    assert data["original_transcript"] == "I feel dizzy."
    assert data["english_transcript"] == "I feel dizzy."
    assert data["detected_language"] == "en"
    assert data["translated_to_english"] is False


def test_audio_endpoints_reject_manual_language_selection(
    client: TestClient,
) -> None:
    stt_response = client.post(
        "/stt/transcribe",
        data={"language": "en"},
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert stt_response.status_code == 400
    assert "language" in stt_response.json()["detail"]

    patient_id = client.post(
        "/patients",
        json={
            "full_name": "Demo Patient",
            "age": 72,
            "sex": "female",
        },
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]
    intake_response = client.post(
        f"/intake/{encounter_id}/audio",
        data={"language": "en"},
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert intake_response.status_code == 400
    assert "language" in intake_response.json()["detail"]

    translation_provider_response = client.post(
        "/stt/transcribe",
        data={"translation_provider": "nllb"},
        files={"file": ("patient_audio.wav", b"fake-audio", "audio/wav")},
    )

    assert translation_provider_response.status_code == 400
    assert "translation_provider" in translation_provider_response.json()["detail"]


def test_unsupported_audio_extension_returns_400(client: TestClient) -> None:
    response = client.post(
        "/stt/transcribe",
        files={"file": ("patient_audio.txt", b"fake-audio", "text/plain")},
    )

    assert response.status_code == 400
    assert "Unsupported audio extension" in response.json()["detail"]


def test_missing_audio_file_returns_clear_error(client: TestClient) -> None:
    response = client.post("/stt/transcribe", data={})

    assert response.status_code == 400
    assert response.json()["detail"] == "Audio file is required in form field 'file'."


def test_no_separate_translation_package_is_required() -> None:
    requirements = {
        line.split("==")[0]
        .split(">=")[0]
        .split("<=")[0]
        .split("~=")[0]
        .strip()
        .lower()
        for line in open("requirements.txt", encoding="utf-8")
        if line.strip() and not line.startswith("#")
    }

    blocked_packages = [
        "deep_translator",
        "googletrans",
        "transformers",
        "nllb",
        "opus-mt",
    ]
    for package in blocked_packages:
        assert package not in requirements
