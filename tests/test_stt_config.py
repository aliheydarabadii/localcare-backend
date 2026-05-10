from app.core.config import Settings


def test_faster_whisper_gpu_large_v3_defaults(monkeypatch) -> None:
    for key in [
        "STT_PROVIDER",
        "FASTER_WHISPER_MODEL",
        "FASTER_WHISPER_DEVICE",
        "FASTER_WHISPER_COMPUTE_TYPE",
        "FASTER_WHISPER_VAD_FILTER",
        "FASTER_WHISPER_BEAM_SIZE",
    ]:
        monkeypatch.delenv(key, raising=False)

    settings = Settings(_env_file=None)

    assert settings.STT_PROVIDER == "faster_whisper"
    assert settings.FASTER_WHISPER_MODEL == "large-v3"
    assert settings.FASTER_WHISPER_DEVICE == "cuda"
    assert settings.FASTER_WHISPER_COMPUTE_TYPE == "float16"
    assert settings.FASTER_WHISPER_VAD_FILTER is True
    assert settings.FASTER_WHISPER_BEAM_SIZE == 5


def test_local_cors_defaults_allow_file_and_localhost_origins(monkeypatch) -> None:
    monkeypatch.delenv("CORS_ALLOW_ORIGINS", raising=False)
    monkeypatch.delenv("CORS_ALLOW_ORIGIN_REGEX", raising=False)

    settings = Settings(_env_file=None)

    assert settings.cors_allow_origins() == ["null"]
    assert "localhost" in settings.CORS_ALLOW_ORIGIN_REGEX
    assert "127\\.0\\.0\\.1" in settings.CORS_ALLOW_ORIGIN_REGEX
