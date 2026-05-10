from pydantic import BaseModel, ConfigDict, Field

from app.domain.value_objects import Sex


class PatientCreate(BaseModel):
    full_name: str
    age: int = Field(ge=0)
    sex: Sex

    model_config = ConfigDict(extra="forbid")


class PatientResponse(BaseModel):
    patient_id: str
    full_name: str
    age: int
    sex: Sex
    language: str

    model_config = ConfigDict(from_attributes=True)
