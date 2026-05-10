import gc
import logging
from typing import Any

from app.application.ports.stt_port import (
    SpeechProcessingResult,
    STTPort,
    TranscriptionSegment,
)
from app.core.config import Settings, get_settings


class FasterWhisperSTT(STTPort):
    def __init__(self, settings: Settings | None = None) -> None:
        self.settings = settings or get_settings()
        self.logger = logging.getLogger(__name__)

    def process_audio_to_english(self, audio_path: str) -> SpeechProcessingResult:
        model = self._get_model()
        try:
            segments_iter, info = model.transcribe(
                audio_path,
                task="transcribe",
                vad_filter=self.settings.FASTER_WHISPER_VAD_FILTER,
                beam_size=self.settings.FASTER_WHISPER_BEAM_SIZE,
            )

            original_segments, original_text = self._collect_segments(segments_iter)
            detected_language = getattr(info, "language", None)
            language_probability = getattr(info, "language_probability", None)

            should_translate = (
                self.settings.FORCE_ENGLISH_TRANSLATION_FOR_NON_ENGLISH
                and (detected_language or "").lower() != "en"
            )

            if should_translate:
                translated_segments_iter, _ = model.transcribe(
                    audio_path,
                    task="translate",
                    vad_filter=self.settings.FASTER_WHISPER_VAD_FILTER,
                    beam_size=self.settings.FASTER_WHISPER_BEAM_SIZE,
                )
                english_segments, english_text = self._collect_segments(
                    translated_segments_iter
                )
                translated_to_english = True
            else:
                english_segments = original_segments
                english_text = original_text
                translated_to_english = False

            return SpeechProcessingResult(
                original_text=original_text,
                english_text=english_text,
                detected_language=detected_language,
                language_probability=language_probability,
                original_segments=original_segments,
                english_segments=english_segments,
                translated_to_english=translated_to_english,
                provider="faster_whisper",
            )
        finally:
            del model
            self._release_memory()

    def _collect_segments(
        self,
        segments_iter: Any,
    ) -> tuple[list[TranscriptionSegment], str]:
        segments: list[TranscriptionSegment] = []
        text_parts: list[str] = []
        for segment in segments_iter:
            segment_text = segment.text.strip()
            if segment_text:
                text_parts.append(segment_text)
            segments.append(
                TranscriptionSegment(
                    start=float(segment.start),
                    end=float(segment.end),
                    text=segment_text,
                )
            )
        return segments, " ".join(text_parts).strip()

    def _get_model(self) -> Any:
        try:
            from faster_whisper import WhisperModel
        except ImportError as exc:
            raise RuntimeError(
                "faster-whisper is not installed. Install project dependencies "
                "with `pip install -r requirements.txt`."
            ) from exc

        return WhisperModel(
            self.settings.FASTER_WHISPER_MODEL,
            device=self.settings.FASTER_WHISPER_DEVICE,
            compute_type=self.settings.FASTER_WHISPER_COMPUTE_TYPE,
        )

    def _release_memory(self) -> None:
        gc.collect()
        if self.settings.FASTER_WHISPER_DEVICE != "cuda":
            return

        try:
            import torch
        except ImportError:
            self.logger.debug("torch is not installed; skipped CUDA cache cleanup")
            return

        if torch.cuda.is_available():
            torch.cuda.empty_cache()
            torch.cuda.ipc_collect()
