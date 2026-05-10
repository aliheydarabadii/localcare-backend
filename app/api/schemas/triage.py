from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from app.application.triage_categories import VALID_CHIEF_COMPLAINT_CATEGORIES


class TriageCategoryRequest(BaseModel):
    text: str = Field(min_length=1)

    model_config = ConfigDict(extra="forbid")


class TriageCategoryResponse(BaseModel):
    category: str
    acuity: str
    clinical_note: str
    model_name: str
    disclaimer: str


class TriageBundlePredictionRequest(BaseModel):
    age: int | float | None = None
    sex: str
    chief_complaint: str = Field(
        json_schema_extra={"enum": list(VALID_CHIEF_COMPLAINT_CATEGORIES)},
    )
    systolic_bp: int | float | None = None
    diastolic_bp: int | float | None = None
    heart_rate: int | float | None = None
    respiratory_rate: int | float | None = None
    temperature: int | float | None = None
    spo2: int | float | None = None
    pain_score: int | float | None = None
    clinical_notes: str

    model_config = ConfigDict(extra="forbid")


class TriageBundleInputLineResponse(BaseModel):
    age: int | float | None = None
    sex: str
    chief_complaint: str = Field(
        json_schema_extra={"enum": list(VALID_CHIEF_COMPLAINT_CATEGORIES)},
    )
    systolic_bp: int | float | None = None
    diastolic_bp: int | float | None = None
    heart_rate: int | float | None = None
    respiratory_rate: int | float | None = None
    temperature: int | float | None = None
    spo2: int | float | None = None
    pain_score: int | float | None = None
    clinical_notes: str


class TriageBundlePredictionResponse(BaseModel):
    y_pred: Any
    prediction_set: list[Any]
    set_size: int
    probabilities: dict[str, float]
    threshold: float
    disclaimer: str


class TriageBundleAudioPredictionResponse(BaseModel):
    line: TriageBundleInputLineResponse
    y_pred: Any
    prediction_set: list[Any]
    set_size: int
    probabilities: dict[str, float]
    threshold: float
    disclaimer: str
