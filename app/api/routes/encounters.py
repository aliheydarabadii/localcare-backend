from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_intake_service
from app.api.schemas.encounters import (
    EncounterCreate,
    EncounterDetailResponse,
    EncounterResponse,
)
from app.application.services.intake_service import IntakeService


router = APIRouter(tags=["encounters"])


@router.post(
    "/encounters",
    response_model=EncounterResponse,
    status_code=201,
    summary="Create encounter",
    description="Creates a local intake encounter for an existing patient.",
)
def create_encounter(
    payload: EncounterCreate,
    service: IntakeService = Depends(get_intake_service),
) -> EncounterResponse:
    try:
        encounter = service.create_encounter(
            patient_id=payload.patient_id,
            reason=payload.reason,
        )
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    return EncounterResponse.model_validate(encounter)


@router.get(
    "/encounters/{encounter_id}",
    response_model=EncounterDetailResponse,
    summary="Get full encounter",
    description=(
        "Returns patient data, original transcript, English transcript, detected "
        "language metadata, extracted intake fields, vitals, red flags, missing "
        "questions, and SBAR summary when generated."
    ),
)
def get_encounter(
    encounter_id: str,
    service: IntakeService = Depends(get_intake_service),
) -> dict:
    try:
        return service.get_full_encounter(encounter_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
