from collections.abc import Callable

from fastapi import APIRouter, Depends, File, Form, HTTPException, UploadFile
from starlette.concurrency import run_in_threadpool

from app.api.audio_uploads import cleanup_audio_file, save_upload_file
from app.api.dependencies import (
    get_llm,
    get_repository,
    get_stt,
    get_triage_bundle_predictor,
    get_triage_classifier,
)
from app.api.schemas.triage import (
    TriageBundleAudioPredictionResponse,
    TriageBundlePredictionRequest,
    TriageBundlePredictionResponse,
    TriageCategoryRequest,
    TriageCategoryResponse,
)
from app.application.ports.llm_port import LLMPort
from app.application.ports.repository_port import ClinicalRepositoryPort
from app.application.ports.stt_port import STTPort
from app.application.triage_categories import (
    VALID_CHIEF_COMPLAINT_CATEGORIES,
    normalize_chief_complaint_category,
)
from app.infrastructure.ml.triage_bundle_predictor import TriageBundlePredictor


router = APIRouter(prefix="/triage", tags=["triage"])


@router.post(
    "/category",
    response_model=TriageCategoryResponse,
    summary="Classify English patient text",
    description=(
        "Classifies English patient text into one allowed triage-support "
        "category using local Ollama model medgemma:4b. The request accepts "
        "only a text field."
    ),
)
def classify_triage_category(
    payload: TriageCategoryRequest,
    classifier: Callable[[str], dict] = Depends(get_triage_classifier),
) -> dict:
    try:
        return classifier(payload.text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/{encounter_id}/category",
    response_model=TriageCategoryResponse,
    summary="Classify encounter English transcript",
    description=(
        "Loads the encounter English transcript, passes only that text into the "
        "triage classifier, stores the result, and returns it."
    ),
)
def classify_encounter_triage_category(
    encounter_id: str,
    repository: ClinicalRepositoryPort = Depends(get_repository),
    classifier: Callable[[str], dict] = Depends(get_triage_classifier),
) -> dict:
    encounter = repository.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail="Encounter not found")

    transcript = repository.get_transcript(encounter_id)
    if transcript is None or not transcript.english_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Encounter does not have an English transcript.",
        )

    try:
        result = classifier(transcript.english_text)
    except ValueError as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return repository.save_triage_category(encounter_id, result)


@router.post(
    "/bundle/predict",
    response_model=TriageBundlePredictionResponse,
    summary="Predict triage level from one patient line",
    description=(
        "Runs the bundled local triage_model_bundle.joblib model on one patient "
        "record. The endpoint does not train a model and does not call Ollama."
    ),
)
def predict_triage_bundle(
    payload: TriageBundlePredictionRequest,
    predictor: TriageBundlePredictor = Depends(get_triage_bundle_predictor),
) -> dict:
    line = payload.model_dump()
    try:
        line["chief_complaint"] = normalize_chief_complaint_category(
            line["chief_complaint"],
        )
        return predictor.predict_line(line)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc


@router.post(
    "/bundle/input-from-audio",
    response_model=TriageBundleAudioPredictionResponse,
    summary="Predict triage level from WAV audio and structured fields",
    description=(
        "Accepts a .wav voice file plus structured prehospital fields, "
        "transcribes/translates the audio locally to English, asks the local "
        "LLM for chief_complaint and clinical_notes, validates chief_complaint "
        "against the 28 allowed bundle classes, sends the completed input line "
        "to the bundle predictor, and returns both the line and prediction "
        "result."
    ),
)
async def build_bundle_input_from_audio(
    age: int | None = Form(default=None),
    sex: str = Form(...),
    systolic_bp: int | None = Form(default=None),
    diastolic_bp: int | None = Form(default=None),
    heart_rate: int | None = Form(default=None),
    respiratory_rate: int | None = Form(default=None),
    temperature: float | None = Form(default=None),
    spo2: int | None = Form(default=None),
    pain_score: int | None = Form(default=None),
    file: UploadFile = File(...),
    stt: STTPort = Depends(get_stt),
    llm: LLMPort = Depends(get_llm),
    predictor: TriageBundlePredictor = Depends(get_triage_bundle_predictor),
) -> dict:
    upload = await save_upload_file(file, {"wav"})
    try:
        speech_result = await run_in_threadpool(
            stt.process_audio_to_english,
            upload.path,
        )
        try:
            text_fields = await run_in_threadpool(
                llm.extract_bundle_text_fields,
                speech_result.english_text,
                VALID_CHIEF_COMPLAINT_CATEGORIES,
            )
            chief_complaint = normalize_chief_complaint_category(
                text_fields.chief_complaint,
            )
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        except RuntimeError as exc:
            raise HTTPException(status_code=503, detail=str(exc)) from exc

        line = {
            "age": age,
            "sex": sex,
            "chief_complaint": chief_complaint,
            "systolic_bp": systolic_bp,
            "diastolic_bp": diastolic_bp,
            "heart_rate": heart_rate,
            "respiratory_rate": respiratory_rate,
            "temperature": temperature,
            "spo2": spo2,
            "pain_score": pain_score,
            "clinical_notes": text_fields.clinical_notes,
        }
        try:
            prediction = await run_in_threadpool(predictor.predict_line, line)
        except (FileNotFoundError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"line": line, **prediction}
    finally:
        cleanup_audio_file(upload.path)


@router.post(
    "/{encounter_id}/bundle-predict",
    response_model=TriageBundlePredictionResponse,
    summary="Predict triage level for an encounter",
    description=(
        "Builds one bundle input line from patient demographics, vitals, and "
        "LLM-produced chief_complaint from the stored English transcript. "
        "clinical_notes is generated from the matching acuity template, then "
        "the prediction is stored and returned."
    ),
)
def predict_encounter_triage_bundle(
    encounter_id: str,
    repository: ClinicalRepositoryPort = Depends(get_repository),
    llm: LLMPort = Depends(get_llm),
    predictor: TriageBundlePredictor = Depends(get_triage_bundle_predictor),
) -> dict:
    encounter = repository.get_encounter(encounter_id)
    if encounter is None:
        raise HTTPException(status_code=404, detail="Encounter not found")

    patient = repository.get_patient(encounter.patient_id)
    if patient is None:
        raise HTTPException(status_code=404, detail="Patient not found")

    transcript = repository.get_transcript(encounter_id)
    if transcript is None or not transcript.english_text.strip():
        raise HTTPException(
            status_code=400,
            detail="Encounter does not have an English transcript.",
        )

    vitals = repository.get_vitals(encounter_id)
    try:
        text_fields = llm.extract_bundle_text_fields(
            transcript.english_text,
            VALID_CHIEF_COMPLAINT_CATEGORIES,
        )
        chief_complaint = normalize_chief_complaint_category(
            text_fields.chief_complaint,
        )
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc

    line = {
        "age": patient.age,
        "sex": patient.sex,
        "chief_complaint": chief_complaint,
        "systolic_bp": vitals.blood_pressure_systolic if vitals else None,
        "diastolic_bp": vitals.blood_pressure_diastolic if vitals else None,
        "heart_rate": vitals.heart_rate if vitals else None,
        "respiratory_rate": vitals.respiratory_rate if vitals else None,
        "temperature": vitals.temperature_c if vitals else None,
        "spo2": vitals.spo2 if vitals else None,
        "pain_score": vitals.pain_score if vitals else None,
        "clinical_notes": text_fields.clinical_notes,
    }

    try:
        result = predictor.predict_line(line)
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return repository.save_triage_bundle_prediction(encounter_id, result)
