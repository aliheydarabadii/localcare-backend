from app.domain.models import Vitals
from app.domain.rules import evaluate_red_flags


def test_red_flag_detection_from_transcript_and_vitals() -> None:
    flags = evaluate_red_flags(
        transcript_text=(
            "I have shortness of breath, chest pain, passed out, "
            "and severe bleeding."
        ),
        vitals=Vitals(
            blood_pressure_systolic=180,
            blood_pressure_diastolic=95,
            heart_rate=118,
            spo2=94,
            temperature_c=38.5,
        ),
    )

    messages = {flag.message for flag in flags}

    assert "Shortness of breath reported by patient" in messages
    assert "Chest pain reported by patient" in messages
    assert "Fainting or loss of consciousness reported by patient" in messages
    assert "Severe bleeding reported by patient" in messages
    assert "Elevated heart rate entered: 118 bpm" in messages
    assert "Low oxygen saturation entered: 94%" in messages
    assert "High systolic blood pressure entered: 180 mmHg" in messages
    assert "Elevated temperature entered: 38.5 C" in messages
