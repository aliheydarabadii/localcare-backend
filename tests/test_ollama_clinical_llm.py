import pytest

from app.application.triage_categories import VALID_CHIEF_COMPLAINT_CATEGORIES
from app.infrastructure.llm.ollama_clinical_llm import OllamaClinicalLLM


class FakeOllamaClinicalLLM(OllamaClinicalLLM):
    def __init__(self, output: str | list[str]) -> None:
        super().__init__(
            model_name="medgemma:4b",
            ollama_url="http://127.0.0.1:11434/api/generate",
        )
        self.outputs = [output] if isinstance(output, str) else list(output)
        self.prompts: list[str] = []

    @property
    def prompt(self) -> str:
        return self.prompts[-1] if self.prompts else ""

    def _call_ollama_model(self, prompt: str) -> str:
        self.prompts.append(prompt)
        return self.outputs.pop(0)


def test_ollama_clinical_extractor_returns_structured_extraction() -> None:
    llm = FakeOllamaClinicalLLM(
        """
        {
          "chief_complaint": "back injury",
          "symptoms": ["back injury", "fall injury"],
          "onset": null,
          "severity": null,
          "medications": null,
          "allergies": null,
          "missing_questions": []
        }
        """
    )

    extraction = llm.extract_clinical_intake(
        "I fell down the stairs of my house and I think my back is broken."
    )

    assert extraction.chief_complaint == "back injury"
    assert extraction.symptoms == ["back injury", "fall injury"]
    assert "Do you have chest pain?" in extraction.missing_questions
    assert "Do you have shortness of breath?" in extraction.missing_questions
    assert "Do not diagnose" in llm.prompt


def test_ollama_clinical_extractor_uses_first_symptom_if_chief_missing() -> None:
    llm = FakeOllamaClinicalLLM(
        """
        {
          "chief_complaint": null,
          "symptoms": ["shortness of breath"],
          "onset": "today",
          "severity": "severe",
          "medications": "No medications reported",
          "allergies": "No allergies reported",
          "missing_questions": []
        }
        """
    )

    extraction = llm.extract_clinical_intake("I feel short of breath today.")

    assert extraction.chief_complaint == "shortness of breath"
    assert extraction.onset == "today"
    assert extraction.severity == "severe"
    assert "Do you have shortness of breath?" not in extraction.missing_questions


def test_ollama_clinical_extractor_returns_bundle_text_fields() -> None:
    llm = FakeOllamaClinicalLLM(
        """
        {
          "chief_complaint": "Back pain"
        }
        """
    )

    fields = llm.extract_bundle_text_fields(
        "I fell down the stairs of my house and I think my back is broken.",
        VALID_CHIEF_COMPLAINT_CATEGORIES,
    )

    assert fields.chief_complaint == "Back pain"
    assert (
        fields.clinical_notes
        == "Patient presents with Back pain. Patient alert and oriented. "
        "Moderate discomfort noted. Full workup planned."
    )
    assert '"clinical_notes"' not in llm.prompt
    assert "- Back pain" in llm.prompt
    assert "- Massive hemorrhage" in llm.prompt
    assert "Do not diagnose" in llm.prompt


def test_ollama_clinical_extractor_rejects_unknown_bundle_category() -> None:
    llm = FakeOllamaClinicalLLM([
        """
        {
          "chief_complaint": "orthopedic trauma"
        }
        """,
        """
        {
          "chief_complaint": "orthopedic trauma"
        }
        """,
    ])

    with pytest.raises(ValueError, match="28 allowed bundle classes"):
        llm.extract_bundle_text_fields(
            "I fell down the stairs.",
            VALID_CHIEF_COMPLAINT_CATEGORIES,
        )


def test_ollama_clinical_extractor_retries_sore_throat_to_cold_symptoms() -> None:
    llm = FakeOllamaClinicalLLM([
        """
        {
          "chief_complaint": "Sore throat"
        }
        """,
        """
        {
          "chief_complaint": "Cold symptoms"
        }
        """,
    ])

    fields = llm.extract_bundle_text_fields(
        "My throat hurts and I have a runny nose.",
        VALID_CHIEF_COMPLAINT_CATEGORIES,
    )

    assert fields.chief_complaint == "Cold symptoms"
    assert fields.clinical_notes == (
        "Patient here for Cold symptoms. Patient stable, minimal distress. "
        "Routine evaluation indicated."
    )
    assert len(llm.prompts) == 2
    assert "Invalid value: 'Sore throat'" in llm.prompt
    assert 'sore throat, runny nose, congestion -> "Cold symptoms"' in llm.prompt


def test_ollama_clinical_extractor_retries_any_invalid_category() -> None:
    llm = FakeOllamaClinicalLLM([
        """
        {
          "chief_complaint": "orthopedic trauma"
        }
        """,
        """
        {
          "chief_complaint": "Minor injury"
        }
        """,
    ])

    fields = llm.extract_bundle_text_fields(
        "I twisted my ankle after falling.",
        VALID_CHIEF_COMPLAINT_CATEGORIES,
    )

    assert fields.chief_complaint == "Minor injury"
    assert fields.clinical_notes == (
        "Patient here for Minor injury. Patient stable, minimal distress. "
        "Routine evaluation indicated."
    )
    assert len(llm.prompts) == 2
    assert "Invalid value: 'orthopedic trauma'" in llm.prompt
    assert "For every invalid or free-text chief_complaint" in llm.prompt
    assert "choose the closest allowed class" in llm.prompt
