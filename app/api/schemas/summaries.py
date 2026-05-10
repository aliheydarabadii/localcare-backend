from pydantic import BaseModel, ConfigDict


class SBARSummaryResponse(BaseModel):
    situation: str
    background: str
    assessment_data: str
    red_flag_highlights: list[str]
    missing_information: list[str]
    clinician_review_note: str
    disclaimer: str

    model_config = ConfigDict(from_attributes=True)
