from collections.abc import Generator

import numpy as np
import pandas as pd
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import create_engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.dependencies import (
    get_db_session,
    get_llm,
    get_stt,
    get_triage_bundle_predictor,
)
from app.application.ports.llm_port import BundleTextFields
from app.application.triage_categories import generate_bundle_clinical_note
from app.application.ports.stt_port import SpeechProcessingResult, TranscriptionSegment
from app.infrastructure.db.database import Base
from app.infrastructure.db.models import (  # noqa: F401
    EncounterORM,
    ExtractionORM,
    PatientORM,
    RedFlagORM,
    SummaryORM,
    TranscriptORM,
    TriageBundlePredictionORM,
    TriageCategoryORM,
    VitalsORM,
)
from app.infrastructure.ml.triage_bundle_predictor import (
    DISCLAIMER,
    TriageBundlePredictor,
)
from app.infrastructure.llm.mock_llm import MockClinicalLLM
from app.infrastructure.stt.mock_stt import MockSTT
from app.main import create_app


class FakeModel:
    def predict_proba(self, x_new):
        return np.array([[0.03, 0.62, 0.31, 0.04, 0.0]])

    def predict(self, x_new):
        return np.array([2])


class HighThresholdFakeModel:
    def predict_proba(self, x_new):
        return np.array([[0.12, 0.15933333333333333, 0.26066666666666666, 0.33, 0.13]])

    def predict(self, x_new):
        return np.array([4])


class FakeEmbedder:
    def __init__(self) -> None:
        self.texts: list[str] = []

    def encode(
        self,
        texts,
        show_progress_bar: bool,
        normalize_embeddings: bool,
    ):
        self.texts = list(texts)
        return np.array([[0.1, 0.2]])


class FakeBundlePredictor(TriageBundlePredictor):
    def __init__(self) -> None:
        super().__init__("fake.joblib")
        self.embedder = FakeEmbedder()

    def _load_bundle(self):
        return {
            "model": FakeModel(),
            "class_labels": np.array([1, 2, 3, 4, 5]),
            "threshold": 0.25,
            "prehospital_features": [
                "age",
                "sex",
                "chief_complaint",
                "systolic_bp",
                "diastolic_bp",
                "heart_rate",
                "respiratory_rate",
                "temperature",
                "spo2",
                "pain_score",
            ],
            "text_feature": "clinical_notes",
            "num_raw": [
                "age",
                "systolic_bp",
                "diastolic_bp",
                "heart_rate",
                "respiratory_rate",
                "temperature",
                "spo2",
                "pain_score",
            ],
            "embedding_cols": ["emb_0", "emb_1"],
            "embedding_model_name": "local-test-embedder",
        }

    def _get_embedder(self):
        return self.embedder


class HighThresholdFakeBundlePredictor(FakeBundlePredictor):
    def _load_bundle(self):
        bundle = super()._load_bundle()
        bundle["model"] = HighThresholdFakeModel()
        bundle["threshold"] = 0.9999810850313817
        return bundle


class BundleTextFieldLLM:
    def __init__(self) -> None:
        self.allowed_chief_complaints = None

    def extract_clinical_intake(self, transcript: str):
        return MockClinicalLLM().extract_clinical_intake(transcript)

    def extract_bundle_text_fields(
        self,
        transcript: str,
        allowed_chief_complaints=None,
    ) -> BundleTextFields:
        self.allowed_chief_complaints = allowed_chief_complaints
        return BundleTextFields(
            chief_complaint="back injury",
            clinical_notes=generate_bundle_clinical_note("back injury"),
        )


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


def example_line() -> dict:
    return {
        "age": 72,
        "sex": "F",
        "chief_complaint": "Severe shortness of breath",
        "systolic_bp": 150,
        "diastolic_bp": 95,
        "heart_rate": 118,
        "respiratory_rate": 24,
        "temperature": 37.9,
        "spo2": 94,
        "pain_score": 6,
        "clinical_notes": (
            "I feel dizzy and my heart is beating fast. "
            "I also feel short of breath."
        ),
    }


def test_predict_line_accepts_one_dict_and_returns_prediction_fields() -> None:
    result = FakeBundlePredictor().predict_line(example_line())

    assert result["y_pred"] == 2
    assert result["prediction_set"] == [2, 3]
    assert result["set_size"] == 2
    assert result["probabilities"] == {
        "1": 0.03,
        "2": 0.62,
        "3": 0.31,
        "4": 0.04,
        "5": 0.0,
    }
    assert result["threshold"] == 0.25
    assert result["disclaimer"] == DISCLAIMER


def test_empty_threshold_set_falls_back_to_y_pred() -> None:
    result = HighThresholdFakeBundlePredictor().predict_line(example_line())

    assert result["y_pred"] == 4
    assert result["prediction_set"] == [4]
    assert result["set_size"] == 1
    assert result["threshold"] == 0.9999810850313817


def test_predict_line_builds_one_row_dataframe() -> None:
    class CapturingPredictor(TriageBundlePredictor):
        def __init__(self) -> None:
            super().__init__("fake.joblib")
            self.shape = None

        def predict_dataframe(self, df_new):
            self.shape = df_new.shape
            return pd.DataFrame(
                [
                    {
                        "y_pred": 2,
                        "prediction_set": [2, 3],
                        "set_size": 2,
                        "probabilities": {"2": 0.62, "3": 0.31},
                        "threshold": 0.25,
                    }
                ]
            )

    predictor = CapturingPredictor()
    predictor.predict_line(example_line())

    assert predictor.shape[0] == 1


def test_missing_numeric_values_are_coerced_to_nan() -> None:
    predictor = FakeBundlePredictor()
    df = pd.DataFrame([{**example_line(), "heart_rate": "", "spo2": "NA"}])

    cleaned = predictor._clean_inference_df(df)

    assert pd.isna(cleaned.loc[0, "heart_rate"])
    assert pd.isna(cleaned.loc[0, "spo2"])


def test_sex_is_uppercased() -> None:
    predictor = FakeBundlePredictor()
    df = pd.DataFrame([{**example_line(), "sex": " f "}])

    cleaned = predictor._clean_inference_df(df)

    assert cleaned.loc[0, "sex"] == "F"


def test_empty_chief_complaint_becomes_nan() -> None:
    predictor = FakeBundlePredictor()
    df = pd.DataFrame([{**example_line(), "chief_complaint": ""}])

    cleaned = predictor._clean_inference_df(df)

    assert pd.isna(cleaned.loc[0, "chief_complaint"])


def test_bundle_load_failure_raises_clear_version_error(tmp_path) -> None:
    bundle_path = tmp_path / "triage_model_bundle.joblib"
    bundle_path.write_bytes(b"not-a-real-bundle")

    class BrokenJoblib:
        def load(self, bundle_file):
            raise AttributeError("Can't get attribute '_RemainderColsList'")

    class BrokenPredictor(TriageBundlePredictor):
        def _import_joblib(self):
            return BrokenJoblib()

    with pytest.raises(ValueError) as exc_info:
        BrokenPredictor(str(bundle_path))._load_bundle()

    assert "Could not load triage model bundle" in str(exc_info.value)
    assert "scikit-learn 1.6.1" in str(exc_info.value)


def test_missing_embedding_model_raises_clear_offline_error() -> None:
    TriageBundlePredictor._embedder_cache.clear()

    class BrokenSentenceTransformers:
        class SentenceTransformer:
            def __init__(self, *args, **kwargs):
                raise OSError("offline cache miss")

    class BrokenPredictor(TriageBundlePredictor):
        def _load_bundle(self):
            return {"embedding_model_name": "local-test-embedder"}

        def _import_sentence_transformers(self):
            return BrokenSentenceTransformers()

    with pytest.raises(ValueError) as exc_info:
        BrokenPredictor()._get_embedder()

    assert "Embedding model 'local-test-embedder' was not found" in str(exc_info.value)
    assert "cache the exact embedding model" in str(exc_info.value)


def test_bundle_predict_endpoint_response_includes_disclaimer(
    client: TestClient,
) -> None:
    client.app.dependency_overrides[get_triage_bundle_predictor] = (
        lambda: FakeBundlePredictor()
    )

    response = client.post("/triage/bundle/predict", json=example_line())

    assert response.status_code == 200
    assert response.json()["disclaimer"] == DISCLAIMER


def test_bundle_predict_endpoint_rejects_invalid_chief_complaint(
    client: TestClient,
) -> None:
    client.app.dependency_overrides[get_triage_bundle_predictor] = (
        lambda: FakeBundlePredictor()
    )

    response = client.post(
        "/triage/bundle/predict",
        json={**example_line(), "chief_complaint": "orthopedic trauma"},
    )

    assert response.status_code == 400
    assert "28 allowed bundle classes" in response.json()["detail"]


def test_encounter_endpoint_uses_english_transcript_as_clinical_notes(
    client: TestClient,
) -> None:
    captured: dict[str, str] = {}

    class CapturingPredictor:
        def predict_line(self, line: dict) -> dict:
            captured.update(line)
            return {
                "y_pred": 2,
                "prediction_set": [2, 3],
                "set_size": 2,
                "probabilities": {"1": 0.03, "2": 0.62, "3": 0.31},
                "threshold": 0.25,
                "disclaimer": DISCLAIMER,
            }

    client.app.dependency_overrides[get_triage_bundle_predictor] = (
        lambda: CapturingPredictor()
    )
    patient_id = client.post(
        "/patients",
        json={"full_name": "Demo Patient", "age": 72, "sex": "female"},
    ).json()["patient_id"]
    encounter_id = client.post(
        "/encounters",
        json={"patient_id": patient_id, "reason": "spoken symptom intake"},
    ).json()["encounter_id"]
    client.post(
        f"/intake/{encounter_id}/transcript",
        json={"transcript": "I feel short of breath."},
    )
    client.post(
        f"/intake/{encounter_id}/vitals",
        json={
            "blood_pressure_systolic": 150,
            "blood_pressure_diastolic": 95,
            "heart_rate": 118,
            "respiratory_rate": 24,
            "temperature_c": 37.9,
            "spo2": 94,
            "pain_score": 6,
        },
    )

    response = client.post(f"/triage/{encounter_id}/bundle-predict")

    assert response.status_code == 200
    assert captured["clinical_notes"] == (
        "Patient c/o Severe shortness of breath. Patient in moderate distress. "
        "Rapid assessment indicates emergent condition. Vital signs concerning."
    )
    assert captured["chief_complaint"] == "Severe shortness of breath"
    assert captured["systolic_bp"] == 150
    assert captured["diastolic_bp"] == 95
    assert captured["respiratory_rate"] == 24
    assert captured["temperature"] == 37.9
    assert captured["pain_score"] == 6
    assert response.json()["disclaimer"] == DISCLAIMER


def test_bundle_input_from_wav_audio_runs_prediction_with_completed_line(
    client: TestClient,
) -> None:
    captured: dict = {}

    class CapturingPredictor:
        def predict_line(self, line: dict) -> dict:
            captured.update(line)
            return {
                "y_pred": 2,
                "prediction_set": [2, 3],
                "set_size": 2,
                "probabilities": {
                    "1": 0.03,
                    "2": 0.62,
                    "3": 0.31,
                    "4": 0.04,
                    "5": 0.0,
                },
                "threshold": 0.25,
                "disclaimer": DISCLAIMER,
            }

    speech_result = SpeechProcessingResult(
        original_text="I feel short of breath.",
        english_text="I feel short of breath.",
        detected_language="en",
        language_probability=0.99,
        original_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text="I feel short of breath.")
        ],
        english_segments=[
            TranscriptionSegment(start=0.0, end=4.0, text="I feel short of breath.")
        ],
        translated_to_english=False,
        provider="faster_whisper",
    )
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(result=speech_result)
    client.app.dependency_overrides[get_triage_bundle_predictor] = (
        lambda: CapturingPredictor()
    )

    response = client.post(
        "/triage/bundle/input-from-audio",
        data={
            "age": "72",
            "sex": "F",
            "systolic_bp": "150",
            "diastolic_bp": "95",
            "heart_rate": "118",
            "respiratory_rate": "24",
            "temperature": "37.9",
            "spo2": "94",
            "pain_score": "6",
        },
        files={"file": ("voice.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    expected_line = {
        "age": 72,
        "sex": "F",
        "chief_complaint": "Severe shortness of breath",
        "systolic_bp": 150,
        "diastolic_bp": 95,
        "heart_rate": 118,
        "respiratory_rate": 24,
        "temperature": 37.9,
        "spo2": 94,
        "pain_score": 6,
        "clinical_notes": (
            "Patient c/o Severe shortness of breath. Patient in moderate distress. "
            "Rapid assessment indicates emergent condition. Vital signs concerning."
        ),
    }
    assert captured == expected_line
    assert response.json() == {
        "line": expected_line,
        "y_pred": 2,
        "prediction_set": [2, 3],
        "set_size": 2,
        "probabilities": {
            "1": 0.03,
            "2": 0.62,
            "3": 0.31,
            "4": 0.04,
            "5": 0.0,
        },
        "threshold": 0.25,
        "disclaimer": DISCLAIMER,
    }


def test_bundle_input_from_audio_uses_llm_text_fields(client: TestClient) -> None:
    captured: dict = {}

    class CapturingPredictor:
        def predict_line(self, line: dict) -> dict:
            captured.update(line)
            return {
                "y_pred": 4,
                "prediction_set": [4],
                "set_size": 1,
                "probabilities": {"4": 0.33},
                "threshold": 0.9999810850313817,
                "disclaimer": DISCLAIMER,
            }

    speech_result = SpeechProcessingResult(
        original_text="I fell down the stairs and I think my back is broken.",
        english_text="I fell down the stairs and I think my back is broken.",
        detected_language="en",
        language_probability=0.99,
        original_segments=[
            TranscriptionSegment(
                start=0.0,
                end=4.0,
                text="I fell down the stairs and I think my back is broken.",
            )
        ],
        english_segments=[
            TranscriptionSegment(
                start=0.0,
                end=4.0,
                text="I fell down the stairs and I think my back is broken.",
            )
        ],
        translated_to_english=False,
        provider="faster_whisper",
    )
    client.app.dependency_overrides[get_stt] = lambda: MockSTT(result=speech_result)
    llm = BundleTextFieldLLM()
    client.app.dependency_overrides[get_llm] = lambda: llm
    client.app.dependency_overrides[get_triage_bundle_predictor] = (
        lambda: CapturingPredictor()
    )

    response = client.post(
        "/triage/bundle/input-from-audio",
        data={
            "age": "72",
            "sex": "F",
            "systolic_bp": "150",
            "diastolic_bp": "95",
            "heart_rate": "118",
            "respiratory_rate": "24",
            "temperature": "37.9",
            "spo2": "94",
            "pain_score": "6",
        },
        files={"file": ("voice.wav", b"fake-audio", "audio/wav")},
    )

    assert response.status_code == 200
    assert "Back pain" in llm.allowed_chief_complaints
    assert "Massive hemorrhage" in llm.allowed_chief_complaints
    assert captured["chief_complaint"] == "Back pain"
    assert (
        captured["clinical_notes"]
        == "Patient presents with Back pain. Patient alert and oriented. "
        "Moderate discomfort noted. Full workup planned."
    )
    assert response.json()["line"]["chief_complaint"] == "Back pain"
    assert response.json()["line"]["clinical_notes"] == (
        "Patient presents with Back pain. Patient alert and oriented. "
        "Moderate discomfort noted. Full workup planned."
    )


def test_bundle_input_from_audio_rejects_non_wav_file(client: TestClient) -> None:
    response = client.post(
        "/triage/bundle/input-from-audio",
        data={"sex": "F"},
        files={"file": ("voice.mp3", b"fake-audio", "audio/mpeg")},
    )

    assert response.status_code == 400
    assert "Supported extensions: wav" in response.json()["detail"]
