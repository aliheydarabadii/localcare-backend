from fastapi import APIRouter, Depends

from app.api.dependencies import get_intake_service
from app.api.schemas.patients import PatientCreate, PatientResponse
from app.application.services.intake_service import IntakeService


router = APIRouter(tags=["patients"])


@router.post(
    "/patients",
    response_model=PatientResponse,
    status_code=201,
    summary="Create patient",
    description=(
        "Creates a local patient record. Spoken language is not selected here; "
        "audio language is detected automatically during transcription."
    ),
)
def create_patient(
    payload: PatientCreate,
    service: IntakeService = Depends(get_intake_service),
) -> PatientResponse:
    patient = service.create_patient(
        full_name=payload.full_name,
        age=payload.age,
        sex=payload.sex,
    )
    return PatientResponse.model_validate(patient)
