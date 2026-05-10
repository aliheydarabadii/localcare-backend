from collections.abc import Sequence
import json
from typing import Any
from urllib import error, request

from app.application.ports.llm_port import BundleTextFields
from app.application.triage_categories import (
    generate_bundle_clinical_note,
    normalize_exact_chief_complaint_category,
)
from app.core.config import Settings, get_settings
from app.domain.models import ClinicalExtraction
from app.infrastructure.llm.triage_category_classifier import extract_json


class OllamaClinicalLLM:
    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        ollama_url: str | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.model_name = model_name or settings.CLINICAL_LLM_MODEL_NAME
        self.ollama_url = ollama_url or settings.OLLAMA_URL

    def extract_clinical_intake(self, transcript: str) -> ClinicalExtraction:
        if not transcript or not transcript.strip():
            return ClinicalExtraction(
                missing_questions=self._default_missing_questions(),
            )

        prompt = self._build_extraction_prompt(transcript.strip())
        output = self._call_ollama_model(prompt)
        parsed = extract_json(output)
        extraction = self._to_clinical_extraction(parsed)
        return self._with_required_missing_questions(extraction)

    def extract_bundle_text_fields(
        self,
        transcript: str,
        allowed_chief_complaints: Sequence[str] | None = None,
    ) -> BundleTextFields:
        if not transcript or not transcript.strip():
            raise ValueError("transcript must be non-empty to build bundle text fields.")

        prompt = self._build_bundle_text_fields_prompt(
            transcript.strip(),
            allowed_chief_complaints,
        )
        output = self._call_ollama_model(prompt)
        parsed = extract_json(output)

        raw_chief_complaint = self._optional_string(parsed.get("chief_complaint"))
        chief_complaint = self._validate_or_retry_bundle_category(
            transcript=transcript.strip(),
            raw_chief_complaint=raw_chief_complaint,
            allowed_chief_complaints=allowed_chief_complaints,
        )

        return BundleTextFields(
            chief_complaint=chief_complaint,
            clinical_notes=generate_bundle_clinical_note(chief_complaint),
        )

    def _validate_or_retry_bundle_category(
        self,
        transcript: str,
        raw_chief_complaint: str | None,
        allowed_chief_complaints: Sequence[str] | None,
    ) -> str:
        if not allowed_chief_complaints:
            if raw_chief_complaint is None:
                raise ValueError("Model JSON response must include chief_complaint.")
            return raw_chief_complaint

        try:
            return normalize_exact_chief_complaint_category(
                raw_chief_complaint,
                allowed_chief_complaints,
            )
        except ValueError:
            pass

        correction_prompt = self._build_bundle_category_correction_prompt(
            transcript=transcript,
            invalid_chief_complaint=raw_chief_complaint,
            allowed_chief_complaints=allowed_chief_complaints,
        )
        corrected_output = self._call_ollama_model(correction_prompt)
        corrected = extract_json(corrected_output)
        corrected_chief_complaint = self._optional_string(
            corrected.get("chief_complaint"),
        )
        return normalize_exact_chief_complaint_category(
            corrected_chief_complaint,
            allowed_chief_complaints,
        )

    def _build_extraction_prompt(self, transcript: str) -> str:
        return (
            "You are a local clinical intake information extractor. "
            "Extract only information explicitly stated by the patient. "
            "Do not diagnose. Do not recommend treatment. Do not prioritize care. "
            "Do not infer facts that are not present.\n\n"
            "Return only JSON in this exact shape, with no markdown and no extra text:\n"
            "{\n"
            '  "chief_complaint": "string or null",\n'
            '  "symptoms": ["string"],\n'
            '  "onset": "string or null",\n'
            '  "severity": "string or null",\n'
            '  "medications": "string or null",\n'
            '  "allergies": "string or null",\n'
            '  "missing_questions": ["string"]\n'
            "}\n\n"
            "Use concise clinical intake phrases such as "
            '"back injury", "fall injury", "shortness of breath", '
            '"chest pain", "dizziness", "palpitations", "bleeding", '
            'or "fainting or loss of consciousness" when supported by the text.\n\n'
            "Patient English transcript:\n"
            f"{transcript}"
        )

    def _build_bundle_text_fields_prompt(
        self,
        transcript: str,
        allowed_chief_complaints: Sequence[str] | None = None,
    ) -> str:
        allowed_text = ""
        if allowed_chief_complaints:
            allowed_values = "\n".join(
                f"- {chief_complaint}"
                for chief_complaint in allowed_chief_complaints
            )
            allowed_text = (
                "chief_complaint MUST be exactly one of these allowed classes, "
                "or null if no class is supported by the transcript:\n"
                f"{allowed_values}\n\n"
            )

        return (
            "You are a local clinical intake text extractor for an offline triage "
            "support model. Extract only the two fields needed by the model from "
            "the English transcript. Do not diagnose. Do not recommend treatment. "
            "Do not prioritize care. Do not add facts that are not stated.\n\n"
            "Return only JSON in this exact shape, with no markdown and no extra text:\n"
            "{\n"
            '  "chief_complaint": "ONE_ALLOWED_CATEGORY"\n'
            "}\n\n"
            f"{allowed_text}"
            "Category mapping examples:\n"
            "- sore throat -> Cold symptoms\n"
            "- back injury or broken back -> Back pain\n"
            "- shortness of breath -> Severe shortness of breath\n"
            "- difficulty breathing -> Severe respiratory distress\n"
            "- bleeding or hemorrhage -> Massive hemorrhage\n"
            "- medication refill -> Prescription refill\n\n"
            "Patient English transcript:\n"
            f"{transcript}"
        )

    def _build_bundle_category_correction_prompt(
        self,
        transcript: str,
        invalid_chief_complaint: str | None,
        allowed_chief_complaints: Sequence[str],
    ) -> str:
        allowed_values = "\n".join(
            f"- {chief_complaint}"
            for chief_complaint in allowed_chief_complaints
        )
        return (
            "Your previous chief_complaint was invalid because it was not exactly "
            "one of the allowed classes.\n\n"
            f"Invalid value: {invalid_chief_complaint!r}\n\n"
            "For every invalid or free-text chief_complaint, choose the closest "
            "single class from the full allowed list using the patient transcript. "
            "Do not invent a new label. Do not return the invalid value again. "
            "Return only JSON.\n\n"
            f"{allowed_values}\n\n"
            "Important mappings:\n"
            '- sore throat, runny nose, congestion -> "Cold symptoms"\n'
            '- back injury, broken back -> "Back pain"\n'
            '- shortness of breath -> "Severe shortness of breath"\n'
            '- difficulty breathing -> "Severe respiratory distress"\n'
            '- bleeding or hemorrhage -> "Massive hemorrhage"\n\n'
            "If none of the examples match, still choose the closest allowed class "
            "from the full list above.\n\n"
            "Required JSON format:\n"
            '{\n  "chief_complaint": "ONE_ALLOWED_CATEGORY"\n}\n\n'
            "Patient English transcript:\n"
            f"{transcript}"
        )

    def _call_ollama_model(self, prompt: str) -> str:
        payload = {
            "model": self.model_name,
            "prompt": prompt,
            "stream": False,
        }
        data = json.dumps(payload).encode("utf-8")
        req = request.Request(
            self.ollama_url,
            data=data,
            headers={"Content-Type": "application/json"},
            method="POST",
        )
        try:
            with request.urlopen(req, timeout=120) as response:
                body = response.read().decode("utf-8")
        except error.URLError as exc:
            raise RuntimeError(
                f"Could not reach local Ollama API at {self.ollama_url}."
            ) from exc

        parsed = json.loads(body)
        model_response = parsed.get("response")
        if not isinstance(model_response, str):
            raise ValueError("Ollama response did not include a text response.")
        return model_response

    def _to_clinical_extraction(self, parsed: dict[str, Any]) -> ClinicalExtraction:
        symptoms = self._string_list(parsed.get("symptoms"))
        chief_complaint = self._optional_string(parsed.get("chief_complaint"))
        if chief_complaint is None and symptoms:
            chief_complaint = symptoms[0]

        return ClinicalExtraction(
            chief_complaint=chief_complaint,
            symptoms=symptoms,
            onset=self._optional_string(parsed.get("onset")),
            severity=self._optional_string(parsed.get("severity")),
            medications=self._optional_string(parsed.get("medications")),
            allergies=self._optional_string(parsed.get("allergies")),
            missing_questions=self._string_list(parsed.get("missing_questions")),
        )

    def _with_required_missing_questions(
        self,
        extraction: ClinicalExtraction,
    ) -> ClinicalExtraction:
        missing_questions = list(extraction.missing_questions)
        symptoms_text = " ".join(extraction.symptoms).lower()

        required_questions = []
        if "chest pain" not in symptoms_text:
            required_questions.append("Do you have chest pain?")
        if "shortness of breath" not in symptoms_text and "breath" not in symptoms_text:
            required_questions.append("Do you have shortness of breath?")
        if (
            "faint" not in symptoms_text
            and "loss of consciousness" not in symptoms_text
            and "syncope" not in symptoms_text
        ):
            required_questions.append("Did you faint or lose consciousness?")
        if extraction.medications is None:
            required_questions.append("Are you currently taking any medication?")
        if extraction.allergies is None:
            required_questions.append("Do you have any allergies?")

        existing = {question.lower() for question in missing_questions}
        for question in required_questions:
            if question.lower() not in existing:
                missing_questions.append(question)

        return extraction.model_copy(
            update={"missing_questions": missing_questions},
        )

    def _default_missing_questions(self) -> list[str]:
        return [
            "Do you have chest pain?",
            "Do you have shortness of breath?",
            "Did you faint or lose consciousness?",
            "Are you currently taking any medication?",
            "Do you have any allergies?",
        ]

    def _optional_string(self, value: Any) -> str | None:
        if value is None:
            return None
        if not isinstance(value, str):
            return None
        cleaned = value.strip()
        if cleaned.lower() in {"", "null", "none", "unknown", "n/a", "na"}:
            return None
        return cleaned

    def _string_list(self, value: Any) -> list[str]:
        if not isinstance(value, list):
            return []

        strings: list[str] = []
        seen: set[str] = set()
        for item in value:
            if not isinstance(item, str):
                continue
            cleaned = item.strip()
            if not cleaned:
                continue
            lowered = cleaned.lower()
            if lowered in seen:
                continue
            strings.append(cleaned)
            seen.add(lowered)
        return strings
