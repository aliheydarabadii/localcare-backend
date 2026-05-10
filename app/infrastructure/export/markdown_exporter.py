from app.domain.models import SBARSummary


class MarkdownExporter:
    def export_summary(self, summary: SBARSummary) -> str:
        return "\n\n".join(
            [
                "# LocalCare Intake Summary",
                f"## Situation\n{summary.situation}",
                f"## Background\n{summary.background}",
                f"## Assessment Data\n{summary.assessment_data}",
                "## Red-flag Highlights\n"
                + "\n".join(f"- {item}" for item in summary.red_flag_highlights),
                "## Missing Information\n"
                + "\n".join(f"- {item}" for item in summary.missing_information),
                f"## Clinician Review Note\n{summary.clinician_review_note}",
                f"**Disclaimer:** {summary.disclaimer}",
            ]
        )
