from fastapi import APIRouter, Depends, HTTPException

from app.api.dependencies import get_otc_service
from app.api.schemas.otc import OTCSuggestionResponse
from app.application.services.otc_suggestion_service import OTCSuggestionService


router = APIRouter(tags=["otc"])


@router.post(
    "/encounters/{encounter_id}/otc-suggestions",
    response_model=OTCSuggestionResponse,
    summary="Generate OTC suggestions",
    description=(
        "Retrieves DailyMed excerpts and uses a local model to propose OTC "
        "suggestions for clinician review based on stored intake data. "
        "This endpoint does not diagnose or replace clinician judgment."
    ),
)
def generate_otc_suggestions(
    encounter_id: str,
    service: OTCSuggestionService = Depends(get_otc_service),
) -> dict:
    try:
        result = service.generate_for_encounter(encounter_id)
    except LookupError as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except (FileNotFoundError, ValueError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    return {"encounter_id": encounter_id, **result.model_dump()}
