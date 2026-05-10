from fastapi import APIRouter

from app.core.config import get_settings


router = APIRouter(tags=["health"])


@router.get(
    "/health",
    summary="Health check",
    description="Returns local service status and execution mode.",
)
def health() -> dict[str, str]:
    return {"status": "ok", "mode": get_settings().mode}
