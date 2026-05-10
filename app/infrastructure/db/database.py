from collections.abc import Generator

from sqlalchemy import create_engine, text
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import get_settings


class Base(DeclarativeBase):
    pass


settings = get_settings()
connect_args = (
    {"check_same_thread": False}
    if settings.database_url.startswith("sqlite")
    else {}
)
engine = create_engine(settings.database_url, connect_args=connect_args)
SessionLocal = sessionmaker(bind=engine, autoflush=False, expire_on_commit=False)


def init_db() -> None:
    from app.infrastructure.db import models  # noqa: F401

    Base.metadata.create_all(bind=engine)
    _migrate_sqlite_transcripts()
    _migrate_sqlite_vitals()


def _migrate_sqlite_transcripts() -> None:
    if not settings.database_url.startswith("sqlite"):
        return

    with engine.begin() as connection:
        rows = connection.execute(text("PRAGMA table_info(transcripts)")).mappings()
        columns = {row["name"] for row in rows}
        if not columns:
            return

        if "original_transcript_text" not in columns:
            connection.execute(
                text("ALTER TABLE transcripts ADD COLUMN original_transcript_text TEXT")
            )
        if "english_transcript_text" not in columns:
            connection.execute(
                text("ALTER TABLE transcripts ADD COLUMN english_transcript_text TEXT")
            )
        if "translated_to_english" not in columns:
            connection.execute(
                text(
                    "ALTER TABLE transcripts ADD COLUMN "
                    "translated_to_english INTEGER NOT NULL DEFAULT 0"
                )
            )
        if "stt_provider" not in columns:
            connection.execute(
                text(
                    "ALTER TABLE transcripts ADD COLUMN "
                    "stt_provider TEXT NOT NULL DEFAULT 'manual'"
                )
            )

        if "transcript_text" in columns:
            connection.execute(
                text(
                    "UPDATE transcripts SET "
                    "original_transcript_text = COALESCE(original_transcript_text, transcript_text), "
                    "english_transcript_text = COALESCE(english_transcript_text, transcript_text)"
                )
            )


def _migrate_sqlite_vitals() -> None:
    if not settings.database_url.startswith("sqlite"):
        return

    with engine.begin() as connection:
        rows = connection.execute(text("PRAGMA table_info(vitals)")).mappings()
        columns = {row["name"] for row in rows}
        if not columns:
            return

        if "respiratory_rate" not in columns:
            connection.execute(
                text("ALTER TABLE vitals ADD COLUMN respiratory_rate INTEGER")
            )
        if "pain_score" not in columns:
            connection.execute(text("ALTER TABLE vitals ADD COLUMN pain_score INTEGER"))


def get_db_session() -> Generator[Session, None, None]:
    session = SessionLocal()
    try:
        yield session
    finally:
        session.close()
