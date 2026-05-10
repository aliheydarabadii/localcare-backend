import json
from json import JSONDecodeError
from typing import Any
from urllib import error, request

from app.core.config import get_settings


DISCLAIMER = (
    "This is an experimental triage-support output for clinician review, not an "
    "autonomous triage decision, diagnosis, or treatment recommendation."
)
MODEL_NAME = "medgemma:4b"

VALID_CATEGORIES = (
    "Severe shortness of breath",
    "Chest pain",
    "Fainting or loss of consciousness",
    "Severe bleeding",
    "Possible infection or fever",
    "Dizziness or palpitations",
    "Prescription refill",
    "Medication question",
    "Minor symptoms",
    "Other clinical concern",
)

CATEGORY_ACUITY = {
    "Severe shortness of breath": "emergent",
    "Chest pain": "emergent",
    "Fainting or loss of consciousness": "emergent",
    "Severe bleeding": "emergent",
    "Possible infection or fever": "urgent",
    "Dizziness or palpitations": "urgent",
    "Prescription refill": "routine",
    "Medication question": "routine",
    "Minor symptoms": "standard",
    "Other clinical concern": "standard",
}

NOTE_TEMPLATES = {
    "Severe shortness of breath": (
        "Patient c/o Severe shortness of breath. Patient in moderate distress. "
        "Rapid assessment indicates emergent condition. Vital signs concerning."
    ),
    "Chest pain": (
        "Patient c/o Chest pain. Patient in moderate distress. Rapid assessment "
        "indicates emergent condition. Vital signs concerning."
    ),
    "Fainting or loss of consciousness": (
        "Patient c/o Fainting or loss of consciousness. Rapid assessment "
        "indicates emergent condition. Clinician review required."
    ),
    "Severe bleeding": (
        "Patient c/o Severe bleeding. Rapid assessment indicates emergent "
        "condition. Clinician review required."
    ),
    "Possible infection or fever": (
        "Patient c/o Possible infection or fever. Rapid assessment indicates "
        "urgent clinician review."
    ),
    "Dizziness or palpitations": (
        "Patient c/o Dizziness or palpitations. Rapid assessment indicates "
        "urgent clinician review."
    ),
    "Prescription refill": (
        "Patient request categorized as Prescription refill. Routine clinician "
        "or staff review indicated."
    ),
    "Medication question": (
        "Patient request categorized as Medication question. Routine clinician "
        "or staff review indicated."
    ),
    "Minor symptoms": (
        "Patient c/o Minor symptoms. Standard clinician review indicated."
    ),
    "Other clinical concern": (
        "Patient c/o Other clinical concern. Standard clinician review indicated."
    ),
}

CATEGORY_ALIASES = {
    "sob": "Severe shortness of breath",
    "shortness of breath": "Severe shortness of breath",
    "severe sob": "Severe shortness of breath",
    "difficulty breathing": "Severe shortness of breath",
    "breathing problem": "Severe shortness of breath",
    "refill": "Prescription refill",
    "med refill": "Prescription refill",
    "medication refill": "Prescription refill",
    "prescription renewal": "Prescription refill",
    "palpitations": "Dizziness or palpitations",
    "dizziness": "Dizziness or palpitations",
    "fever": "Possible infection or fever",
    "infection": "Possible infection or fever",
    "loss of consciousness": "Fainting or loss of consciousness",
    "fainting": "Fainting or loss of consciousness",
    "bleeding": "Severe bleeding",
}


def call_ollama_model(prompt: str) -> str:
    settings = get_settings()
    if settings.TRIAGE_MODEL_NAME != MODEL_NAME:
        raise ValueError("Only TRIAGE_MODEL_NAME=medgemma:4b is supported.")
    payload = {
        "model": MODEL_NAME,
        "prompt": prompt,
        "stream": False,
    }
    data = json.dumps(payload).encode("utf-8")
    req = request.Request(
        settings.OLLAMA_URL,
        data=data,
        headers={"Content-Type": "application/json"},
        method="POST",
    )
    try:
        with request.urlopen(req, timeout=120) as response:
            body = response.read().decode("utf-8")
    except error.URLError as exc:
        raise RuntimeError(
            f"Could not reach local Ollama API at {settings.OLLAMA_URL}."
        ) from exc

    parsed = json.loads(body)
    model_response = parsed.get("response")
    if not isinstance(model_response, str):
        raise ValueError("Ollama response did not include a text response.")
    return model_response


def extract_json(output: str) -> dict[str, Any]:
    try:
        parsed = json.loads(output)
        if isinstance(parsed, dict):
            return parsed
    except JSONDecodeError:
        pass

    decoder = json.JSONDecoder()
    for index, char in enumerate(output):
        if char != "{":
            continue
        try:
            parsed, _ = decoder.raw_decode(output[index:])
        except JSONDecodeError:
            continue
        if isinstance(parsed, dict):
            return parsed

    raise ValueError("Model response did not contain a valid JSON object.")


def build_category_prompt(text: str) -> str:
    categories = "\n".join(f"- {category}" for category in VALID_CATEGORIES)
    return (
        "You are a local triage-support category classifier. "
        "Classify the English patient text into exactly one allowed category.\n\n"
        "Allowed categories:\n"
        f"{categories}\n\n"
        "Return only JSON in this exact shape, with no markdown and no extra text:\n"
        '{\n  "category": "ONE_ALLOWED_CATEGORY"\n}\n\n'
        "Patient text:\n"
        f"{text}"
    )


def normalize_category(category: str) -> str:
    cleaned = category.strip().strip('"').strip("'")
    direct_matches = {
        valid_category.lower(): valid_category for valid_category in VALID_CATEGORIES
    }
    lowered = cleaned.lower()
    if lowered in direct_matches:
        return direct_matches[lowered]
    if lowered in CATEGORY_ALIASES:
        return CATEGORY_ALIASES[lowered]
    raise ValueError(f"Invalid triage category returned by model: {category}")


def generate_clinical_note(category: str) -> str:
    return NOTE_TEMPLATES[category]


def classify_text(text: str) -> dict:
    if not text or not text.strip():
        raise ValueError("text must be a non-empty English patient text string.")

    prompt = build_category_prompt(text.strip())
    output = call_ollama_model(prompt)
    parsed = extract_json(output)
    raw_category = parsed.get("category")
    if not isinstance(raw_category, str):
        raise ValueError("Model JSON response must include a string 'category'.")

    category = normalize_category(raw_category)
    acuity = CATEGORY_ACUITY[category]
    clinical_note = generate_clinical_note(category)
    return {
        "category": category,
        "acuity": acuity,
        "clinical_note": clinical_note,
        "model_name": MODEL_NAME,
        "disclaimer": DISCLAIMER,
    }
