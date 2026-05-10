from dataclasses import dataclass
from pathlib import Path
import tempfile

from fastapi import HTTPException, Request
from starlette.datastructures import UploadFile

from app.core.config import get_settings


SUPPORTED_AUDIO_EXTENSIONS = {"wav", "mp3", "m4a", "webm", "ogg"}


@dataclass(frozen=True)
class SavedAudioUpload:
    path: str
    filename: str


async def save_audio_upload(request: Request) -> SavedAudioUpload:
    settings = get_settings()
    try:
        form = await request.form()
    except Exception as exc:
        raise HTTPException(
            status_code=400,
            detail="Request must be multipart/form-data with audio file field 'file'.",
        ) from exc

    unexpected_fields = sorted(key for key in form.keys() if key != "file")
    if unexpected_fields:
        raise HTTPException(
            status_code=400,
            detail=(
                "Only the 'file' audio upload field is accepted; remove: "
                + ", ".join(unexpected_fields)
            ),
        )

    upload = form.get("file")
    if not isinstance(upload, UploadFile):
        raise HTTPException(
            status_code=400,
            detail="Audio file is required in form field 'file'.",
        )

    return await save_upload_file(upload, SUPPORTED_AUDIO_EXTENSIONS)


async def save_upload_file(
    upload: UploadFile,
    supported_extensions: set[str] | None = None,
) -> SavedAudioUpload:
    settings = get_settings()
    allowed_extensions = supported_extensions or SUPPORTED_AUDIO_EXTENSIONS

    filename = upload.filename or ""
    extension = Path(filename).suffix.lower().lstrip(".")
    if extension not in allowed_extensions:
        supported = ", ".join(sorted(allowed_extensions))
        raise HTTPException(
            status_code=400,
            detail=f"Unsupported audio extension. Supported extensions: {supported}.",
        )

    max_bytes = settings.MAX_AUDIO_UPLOAD_MB * 1024 * 1024
    total_bytes = 0
    temp_file = tempfile.NamedTemporaryFile(
        prefix="localcare_audio_",
        suffix=f".{extension}",
        delete=False,
    )
    temp_path = temp_file.name

    try:
        with temp_file:
            while True:
                chunk = await upload.read(1024 * 1024)
                if not chunk:
                    break
                total_bytes += len(chunk)
                if total_bytes > max_bytes:
                    raise HTTPException(
                        status_code=413,
                        detail=(
                            "Audio upload exceeds maximum size of "
                            f"{settings.MAX_AUDIO_UPLOAD_MB} MB."
                        ),
                    )
                temp_file.write(chunk)
    except HTTPException:
        Path(temp_path).unlink(missing_ok=True)
        raise
    finally:
        await upload.close()

    if total_bytes == 0:
        Path(temp_path).unlink(missing_ok=True)
        raise HTTPException(status_code=400, detail="Audio file is empty.")

    return SavedAudioUpload(path=temp_path, filename=filename)


def cleanup_audio_file(path: str) -> None:
    if not get_settings().SAVE_AUDIO_FILES:
        Path(path).unlink(missing_ok=True)
