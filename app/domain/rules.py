from app.domain.models import RedFlag, Vitals


def _contains_any(text: str, keywords: list[str]) -> bool:
    normalized = text.lower()
    return any(keyword in normalized for keyword in keywords)


def evaluate_red_flags(
    transcript_text: str | None = None,
    vitals: Vitals | None = None,
) -> list[RedFlag]:
    flags: list[RedFlag] = []
    text = transcript_text or ""

    if _contains_any(
        text,
        ["shortness of breath", "short of breath", "difficulty breathing", "breathless"],
    ):
        flags.append(
            RedFlag(
                code="reported_shortness_of_breath",
                message="Shortness of breath reported by patient",
                source="transcript",
            )
        )

    if _contains_any(text, ["chest pain", "chest pressure", "pain in my chest"]):
        flags.append(
            RedFlag(
                code="reported_chest_pain",
                message="Chest pain reported by patient",
                source="transcript",
            )
        )

    if _contains_any(
        text,
        [
            "fainting",
            "fainted",
            "passed out",
            "loss of consciousness",
            "lost consciousness",
            "syncope",
        ],
    ):
        flags.append(
            RedFlag(
                code="reported_fainting_or_loss_of_consciousness",
                message="Fainting or loss of consciousness reported by patient",
                source="transcript",
            )
        )

    if _contains_any(text, ["severe bleeding", "heavy bleeding", "bleeding heavily"]):
        flags.append(
            RedFlag(
                code="reported_severe_bleeding",
                message="Severe bleeding reported by patient",
                source="transcript",
            )
        )

    if vitals is None:
        return flags

    if vitals.heart_rate is not None and vitals.heart_rate >= 110:
        flags.append(
            RedFlag(
                code="elevated_heart_rate",
                message=f"Elevated heart rate entered: {vitals.heart_rate} bpm",
                source="vitals",
            )
        )

    if vitals.spo2 is not None and vitals.spo2 < 95:
        flags.append(
            RedFlag(
                code="low_oxygen_saturation",
                message=f"Low oxygen saturation entered: {vitals.spo2}%",
                source="vitals",
            )
        )

    if (
        vitals.blood_pressure_systolic is not None
        and vitals.blood_pressure_systolic >= 180
    ):
        flags.append(
            RedFlag(
                code="high_systolic_blood_pressure",
                message=(
                    "High systolic blood pressure entered: "
                    f"{vitals.blood_pressure_systolic} mmHg"
                ),
                source="vitals",
            )
        )

    if vitals.temperature_c is not None and vitals.temperature_c >= 38.5:
        flags.append(
            RedFlag(
                code="elevated_temperature",
                message=f"Elevated temperature entered: {vitals.temperature_c:.1f} C",
                source="vitals",
            )
        )

    return flags
