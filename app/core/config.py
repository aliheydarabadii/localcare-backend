from functools import lru_cache
import json

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    app_name: str = "LocalCare Intake Copilot"
    mode: str = "local"
    database_url: str = "sqlite:///./localcare.db"
    log_level: str = "INFO"
    CORS_ALLOW_ORIGINS: str = Field("null", validation_alias="CORS_ALLOW_ORIGINS")
    CORS_ALLOW_ORIGIN_REGEX: str = Field(
        r"^https?://(localhost|127\.0\.0\.1|0\.0\.0\.0|\[::1\])(:\d+)?$",
        validation_alias="CORS_ALLOW_ORIGIN_REGEX",
    )
    STT_PROVIDER: str = Field("faster_whisper", validation_alias="STT_PROVIDER")
    FASTER_WHISPER_MODEL: str = Field(
        "large-v3",
        validation_alias="FASTER_WHISPER_MODEL",
    )
    FASTER_WHISPER_DEVICE: str = Field("cuda", validation_alias="FASTER_WHISPER_DEVICE")
    FASTER_WHISPER_COMPUTE_TYPE: str = Field(
        "float16",
        validation_alias="FASTER_WHISPER_COMPUTE_TYPE",
    )
    FASTER_WHISPER_VAD_FILTER: bool = Field(
        True,
        validation_alias="FASTER_WHISPER_VAD_FILTER",
    )
    FASTER_WHISPER_BEAM_SIZE: int = Field(
        5,
        validation_alias="FASTER_WHISPER_BEAM_SIZE",
    )
    FORCE_ENGLISH_TRANSLATION_FOR_NON_ENGLISH: bool = Field(
        True,
        validation_alias="FORCE_ENGLISH_TRANSLATION_FOR_NON_ENGLISH",
    )
    LLM_PROVIDER: str = Field("ollama", validation_alias="LLM_PROVIDER")
    CLINICAL_LLM_MODEL_NAME: str = Field(
        "medgemma:4b",
        validation_alias="CLINICAL_LLM_MODEL_NAME",
    )
    TRIAGE_MODEL_NAME: str = Field("medgemma:4b", validation_alias="TRIAGE_MODEL_NAME")
    OTC_LLM_MODEL_NAME: str = Field(
        "medgemma:4b",
        validation_alias="OTC_LLM_MODEL_NAME",
    )
    OLLAMA_URL: str = Field(
        "http://127.0.0.1:11434/api/generate",
        validation_alias="OLLAMA_URL",
    )
    DAILYMED_DOCS_PATH: str = Field(
        "./data/dailymed/otc",
        validation_alias="DAILYMED_DOCS_PATH",
    )
    DAILYMED_INDEX_PATH: str = Field(
        "./data/dailymed_index.joblib",
        validation_alias="DAILYMED_INDEX_PATH",
    )
    DAILYMED_EMBEDDING_MODEL_NAME: str = Field(
        "all-MiniLM-L6-v2",
        validation_alias="DAILYMED_EMBEDDING_MODEL_NAME",
    )
    DAILYMED_TOP_K: int = Field(6, validation_alias="DAILYMED_TOP_K")
    DAILYMED_MAX_CHARS: int = Field(1400, validation_alias="DAILYMED_MAX_CHARS")
    DAILYMED_LOCAL_FILES_ONLY: bool = Field(
        True,
        validation_alias="DAILYMED_LOCAL_FILES_ONLY",
    )
    TRIAGE_BUNDLE_PATH: str = Field(
        "./triage_model_bundle.joblib",
        validation_alias="TRIAGE_BUNDLE_PATH",
    )
    SAVE_AUDIO_FILES: bool = Field(False, validation_alias="SAVE_AUDIO_FILES")
    MAX_AUDIO_UPLOAD_MB: int = Field(25, validation_alias="MAX_AUDIO_UPLOAD_MB")

    model_config = SettingsConfigDict(
        env_file=".env",
        env_prefix="LOCALCARE_",
        extra="ignore",
    )

    def cors_allow_origins(self) -> list[str]:
        value = self.CORS_ALLOW_ORIGINS.strip()
        if not value:
            return []
        if value.startswith("["):
            parsed = json.loads(value)
            if not isinstance(parsed, list):
                raise ValueError("CORS_ALLOW_ORIGINS JSON value must be a list.")
            return [str(origin).strip() for origin in parsed if str(origin).strip()]
        return [origin.strip() for origin in value.split(",") if origin.strip()]


@lru_cache
def get_settings() -> Settings:
    return Settings()
