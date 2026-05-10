from app.application.ports.stt_port import (
    SpeechProcessingResult,
    STTPort,
    TranscriptionSegment,
)


class MockSTT(STTPort):
    def __init__(
        self,
        result: SpeechProcessingResult | None = None,
    ) -> None:
        self.result = result or self._default_result()

    def process_audio_to_english(self, audio_path: str) -> SpeechProcessingResult:
        return self.result

    def _default_result(self) -> SpeechProcessingResult:
        original_text = "Mi gira la testa e il cuore batte forte."
        english_text = "I feel dizzy and my heart is beating fast."
        return SpeechProcessingResult(
            original_text=original_text,
            english_text=english_text,
            detected_language="it",
            language_probability=0.99,
            original_segments=[
                TranscriptionSegment(
                    start=0.0,
                    end=4.0,
                    text=original_text,
                )
            ],
            english_segments=[
                TranscriptionSegment(
                    start=0.0,
                    end=4.0,
                    text=english_text,
                )
            ],
            translated_to_english=True,
            provider="faster_whisper",
        )
