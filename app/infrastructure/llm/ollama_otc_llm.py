import json
from typing import Any
from urllib import error, request

from app.core.config import Settings, get_settings
from app.domain.models import OTC_DISCLAIMER, OTCSuggestion, OTCSuggestionResult
from app.infrastructure.llm.triage_category_classifier import extract_json
from app.infrastructure.retrieval.dailymed_retriever import DailyMedDocument


class OllamaOTCLLM:
    def __init__(
        self,
        settings: Settings | None = None,
        model_name: str | None = None,
        ollama_url: str | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.model_name = model_name or settings.OTC_LLM_MODEL_NAME
        self.ollama_url = ollama_url or settings.OLLAMA_URL

    def generate_suggestions(
        self,
        query: str,
        patient_context: dict[str, Any],
        sources: list[DailyMedDocument],
    ) -> OTCSuggestionResult:
        prompt = self._build_prompt(query, patient_context, sources)
        output = self._call_ollama_model(prompt)
        parsed = extract_json(output)
        suggestions = self._parse_suggestions(parsed)
        return OTCSuggestionResult(
            query=query,
            suggestions=suggestions,
            sources=[doc.title for doc in sources],
            model_name=self.model_name,
            disclaimer=OTC_DISCLAIMER,
        )

    def _build_prompt(
        self,
        query: str,
        patient_context: dict[str, Any],
        sources: list[DailyMedDocument],
    ) -> str:
        source_texts = []
        for doc in sources:
            header = f"Title: {doc.title}"
            if doc.url:
                header += f" | URL: {doc.url}"
            source_texts.append(f"{header}\n{doc.text}")
        joined_sources = "\n\n".join(source_texts)

        return (
            "You are a clinical intake assistant providing OTC (over-the-counter) "
            "medication suggestions for clinician review only. "
            "Use ONLY the DailyMed excerpts provided. "
            "Do not diagnose. Do not mention prescription-only drugs. "
            "If the excerpts do not clearly support an OTC option, return an empty list.\n\n"
            "Return only JSON in this exact shape, with no markdown and no extra text:\n"
            "{\n"
            '  "suggestions": [\n'
            "    {\n"
            '      "name": "string",\n'
            '      "rationale": "string",\n'
            '      "key_warnings": ["string"],\n'
            '      "source_titles": ["string"]\n'
            "    }\n"
            "  ]\n"
            "}\n\n"
            "Patient context (structured):\n"
            f"{json.dumps(patient_context, ensure_ascii=True)}\n\n"
            "Retrieval query:\n"
            f"{query}\n\n"
            "DailyMed excerpts:\n"
            f"{joined_sources}"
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

    def _parse_suggestions(self, parsed: dict[str, Any]) -> list[OTCSuggestion]:
        raw = parsed.get("suggestions")
        if not isinstance(raw, list):
            return []

        suggestions: list[OTCSuggestion] = []
        for item in raw:
            if not isinstance(item, dict):
                continue
            name = self._optional_string(item.get("name"))
            rationale = self._optional_string(item.get("rationale"))
            if not name or not rationale:
                continue
            suggestions.append(
                OTCSuggestion(
                    name=name,
                    rationale=rationale,
                    key_warnings=self._string_list(item.get("key_warnings")),
                    source_titles=self._string_list(item.get("source_titles")),
                )
            )
        return suggestions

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
