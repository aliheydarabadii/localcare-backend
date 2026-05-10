from pydantic import BaseModel, ConfigDict, Field

from app.domain.models import OTCSuggestion


class OTCSuggestionResponse(BaseModel):
    encounter_id: str
    query: str
    suggestions: list[OTCSuggestion] = Field(default_factory=list)
    sources: list[str] = Field(default_factory=list)
    model_name: str
    disclaimer: str

    model_config = ConfigDict(from_attributes=True)
