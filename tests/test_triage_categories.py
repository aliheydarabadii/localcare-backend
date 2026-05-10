import pytest

from app.application.triage_categories import (
    VALID_CHIEF_COMPLAINT_CATEGORIES,
    generate_bundle_clinical_note,
    normalize_chief_complaint_category,
    normalize_exact_chief_complaint_category,
)


def test_chief_complaint_category_allow_list_has_28_classes() -> None:
    assert len(VALID_CHIEF_COMPLAINT_CATEGORIES) == 28
    assert "Back pain" in VALID_CHIEF_COMPLAINT_CATEGORIES
    assert "Massive hemorrhage" in VALID_CHIEF_COMPLAINT_CATEGORIES


def test_chief_complaint_category_aliases_map_to_allowed_classes() -> None:
    assert normalize_chief_complaint_category("back injury") == "Back pain"
    assert (
        normalize_chief_complaint_category("shortness of breath")
        == "Severe shortness of breath"
    )
    assert normalize_chief_complaint_category("sore throat") == "Cold symptoms"


def test_chief_complaint_category_rejects_unknown_values() -> None:
    with pytest.raises(ValueError, match="28 allowed bundle classes"):
        normalize_chief_complaint_category("orthopedic trauma")


def test_exact_chief_complaint_category_rejects_aliases() -> None:
    with pytest.raises(ValueError, match="28 allowed bundle classes"):
        normalize_exact_chief_complaint_category("sore throat")

    assert normalize_exact_chief_complaint_category("Cold symptoms") == "Cold symptoms"


def test_generate_bundle_clinical_note_uses_acuity_template() -> None:
    assert generate_bundle_clinical_note("Back pain") == (
        "Patient presents with Back pain. Patient alert and oriented. "
        "Moderate discomfort noted. Full workup planned."
    )
    assert generate_bundle_clinical_note("Massive hemorrhage") == (
        "Patient presenting with Massive hemorrhage. Patient appears critically ill. "
        "Immediate intervention required. Airway assessed, vitals unstable."
    )
