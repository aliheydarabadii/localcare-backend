from collections.abc import Sequence


VALID_CHIEF_COMPLAINT_CATEGORIES: tuple[str, ...] = (
    "Back pain",
    "Medication question",
    "Cold symptoms",
    "Laceration requiring sutures",
    "Chest pain",
    "High fever with confusion",
    "Severe abdominal pain",
    "Minor injury",
    "Moderate abdominal pain",
    "Follow-up visit",
    "Cough",
    "Vomiting",
    "Headache severe",
    "Severe shortness of breath",
    "Fever",
    "Stroke symptoms",
    "Head injury with LOC",
    "Prescription refill",
    "Chronic pain stable",
    "Sprain",
    "Rash",
    "Minor rash",
    "Unresponsive",
    "Mild abdominal discomfort",
    "Seizure ongoing",
    "Severe respiratory distress",
    "Cardiac arrest",
    "Massive hemorrhage",
)

CHIEF_COMPLAINT_ALIASES: dict[str, str] = {
    "abdominal discomfort": "Mild abdominal discomfort",
    "abdominal pain": "Moderate abdominal pain",
    "back injury": "Back pain",
    "bleeding": "Massive hemorrhage",
    "broken back": "Back pain",
    "cold": "Cold symptoms",
    "cut": "Laceration requiring sutures",
    "difficulty breathing": "Severe respiratory distress",
    "fall": "Minor injury",
    "fall injury": "Minor injury",
    "fainting": "Unresponsive",
    "head injury": "Head injury with LOC",
    "laceration": "Laceration requiring sutures",
    "loss of consciousness": "Head injury with LOC",
    "medication": "Medication question",
    "rash mild": "Minor rash",
    "refill": "Prescription refill",
    "respiratory distress": "Severe respiratory distress",
    "severe bleeding": "Massive hemorrhage",
    "shortness of breath": "Severe shortness of breath",
    "sore throat": "Cold symptoms",
    "throat pain": "Cold symptoms",
    "pharyngitis": "Cold symptoms",
    "runny nose": "Cold symptoms",
    "nasal congestion": "Cold symptoms",
    "congestion": "Cold symptoms",
}

CATEGORY_ACUITY: dict[str, str] = {
    "Medication question": "non_urgent",
    "Follow-up visit": "non_urgent",
    "Prescription refill": "non_urgent",
    "Chronic pain stable": "non_urgent",
    "Minor rash": "non_urgent",
    "Cold symptoms": "routine",
    "Minor injury": "routine",
    "Cough": "routine",
    "Sprain": "routine",
    "Rash": "routine",
    "Mild abdominal discomfort": "routine",
    "Back pain": "moderate",
    "Laceration requiring sutures": "moderate",
    "Moderate abdominal pain": "moderate",
    "Vomiting": "moderate",
    "Headache severe": "moderate",
    "Fever": "moderate",
    "Chest pain": "emergent",
    "High fever with confusion": "emergent",
    "Severe abdominal pain": "emergent",
    "Severe shortness of breath": "emergent",
    "Stroke symptoms": "emergent",
    "Head injury with LOC": "emergent",
    "Unresponsive": "critical",
    "Seizure ongoing": "critical",
    "Severe respiratory distress": "critical",
    "Cardiac arrest": "critical",
    "Massive hemorrhage": "critical",
}

NOTE_TEMPLATES: dict[str, str] = {
    "non_urgent": (
        "Patient requesting {category}. Patient ambulatory, no acute distress. "
        "Non-urgent visit."
    ),
    "routine": (
        "Patient here for {category}. Patient stable, minimal distress. "
        "Routine evaluation indicated."
    ),
    "moderate": (
        "Patient presents with {category}. Patient alert and oriented. "
        "Moderate discomfort noted. Full workup planned."
    ),
    "emergent": (
        "Patient c/o {category}. Patient in moderate distress. Rapid assessment "
        "indicates emergent condition. Vital signs concerning."
    ),
    "critical": (
        "Patient presenting with {category}. Patient appears critically ill. "
        "Immediate intervention required. Airway assessed, vitals unstable."
    ),
}


def normalize_chief_complaint_category(
    chief_complaint: str | None,
    allowed_categories: Sequence[str] = VALID_CHIEF_COMPLAINT_CATEGORIES,
    *,
    allow_none: bool = False,
) -> str | None:
    if chief_complaint is None or not chief_complaint.strip():
        if allow_none:
            return None
        raise ValueError(_invalid_chief_complaint_message(chief_complaint))

    allowed_by_lower = {category.lower(): category for category in allowed_categories}
    lowered = chief_complaint.strip().lower()
    if lowered in allowed_by_lower:
        return allowed_by_lower[lowered]

    alias = CHIEF_COMPLAINT_ALIASES.get(lowered)
    if alias and alias.lower() in allowed_by_lower:
        return allowed_by_lower[alias.lower()]

    if allow_none and lowered in {"null", "none", "unknown", "n/a", "na"}:
        return None

    raise ValueError(_invalid_chief_complaint_message(chief_complaint))


def normalize_exact_chief_complaint_category(
    chief_complaint: str | None,
    allowed_categories: Sequence[str] = VALID_CHIEF_COMPLAINT_CATEGORIES,
) -> str:
    if chief_complaint is None or not chief_complaint.strip():
        raise ValueError(_invalid_chief_complaint_message(chief_complaint))

    allowed_by_lower = {category.lower(): category for category in allowed_categories}
    lowered = chief_complaint.strip().lower()
    if lowered in allowed_by_lower:
        return allowed_by_lower[lowered]

    raise ValueError(_invalid_chief_complaint_message(chief_complaint))


def generate_bundle_clinical_note(category: str) -> str:
    normalized_category = normalize_chief_complaint_category(category)
    if normalized_category is None:
        raise ValueError(_invalid_chief_complaint_message(category))
    acuity = CATEGORY_ACUITY.get(normalized_category, "moderate")
    return NOTE_TEMPLATES[acuity].format(category=normalized_category)


def _invalid_chief_complaint_message(chief_complaint: str | None) -> str:
    return (
        "chief_complaint must be exactly one of the 28 allowed bundle classes. "
        f"Received: {chief_complaint!r}."
    )
