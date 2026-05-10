from collections.abc import Sequence
from typing import Protocol

from pydantic import BaseModel, Field

from app.domain.models import ClinicalExtraction


class BundleTextFields(BaseModel):
    chief_complaint: str | None = None
    clinical_notes: str = Field(min_length=1)


class LLMPort(Protocol):
    def extract_clinical_intake(self, transcript: str) -> ClinicalExtraction:
        """Extract structured intake fields without making clinical decisions."""

    def extract_bundle_text_fields(
        self,
        transcript: str,
        allowed_chief_complaints: Sequence[str] | None = None,
    ) -> BundleTextFields:
        """Extract text fields required by the bundle predictor."""
