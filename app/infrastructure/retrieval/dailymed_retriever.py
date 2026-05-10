from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
from typing import Any, ClassVar
import zipfile
import xml.etree.ElementTree as ET

from app.core.config import Settings, get_settings


@dataclass(frozen=True)
class DailyMedDocument:
    doc_id: str
    title: str
    text: str
    url: str | None = None
    source_path: str | None = None


class DailyMedRetriever:
    _index_cache: ClassVar[dict[str, dict[str, Any]]] = {}
    _embedder_cache: ClassVar[dict[str, Any]] = {}

    def __init__(
        self,
        settings: Settings | None = None,
        docs_path: str | None = None,
        index_path: str | None = None,
        embedding_model_name: str | None = None,
        local_files_only: bool | None = None,
        max_chars: int | None = None,
    ) -> None:
        settings = settings or get_settings()
        self.docs_path = Path(docs_path or settings.DAILYMED_DOCS_PATH)
        self.index_path = Path(index_path or settings.DAILYMED_INDEX_PATH)
        self.embedding_model_name = (
            embedding_model_name or settings.DAILYMED_EMBEDDING_MODEL_NAME
        )
        self.local_files_only = (
            local_files_only
            if local_files_only is not None
            else settings.DAILYMED_LOCAL_FILES_ONLY
        )
        self.max_chars = max_chars or settings.DAILYMED_MAX_CHARS

    def retrieve(self, query: str, top_k: int) -> list[DailyMedDocument]:
        if not query or not query.strip():
            return []

        index = self._load_or_build_index()
        docs: list[DailyMedDocument] = index["documents"]
        if not docs:
            return []

        embedder = self._get_embedder()
        np = self._import_numpy()
        query_vec = embedder.encode([query], normalize_embeddings=True)
        scores = (query_vec @ index["embeddings"].T).ravel()
        k = min(max(top_k, 0), len(scores))
        if k == 0:
            return []
        top_indices = np.argsort(scores)[::-1][:k]
        return [docs[int(i)] for i in top_indices]

    def _load_or_build_index(self) -> dict[str, Any]:
        cache_key = str(self.index_path.resolve())
        cached = self._index_cache.get(cache_key)
        if cached:
            return cached

        if self.index_path.exists():
            index = self._load_index()
            if index.get("embedding_model_name") == self.embedding_model_name:
                self._index_cache[cache_key] = index
                return index

        index = self._build_index()
        self._index_cache[cache_key] = index
        return index

    def _build_index(self) -> dict[str, Any]:
        documents = self._load_documents()
        if not documents:
            raise ValueError(
                "No DailyMed documents were loaded. Set DAILYMED_DOCS_PATH to a "
                "file or folder containing DailyMed text or JSON records."
            )

        embedder = self._get_embedder()
        texts = [doc.text for doc in documents]
        embeddings = embedder.encode(
            texts,
            show_progress_bar=False,
            normalize_embeddings=True,
        )

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        index = {
            "documents": documents,
            "embeddings": embeddings,
            "embedding_model_name": self.embedding_model_name,
            "docs_path": str(self.docs_path),
        }
        joblib = self._import_joblib()
        joblib.dump(index, self.index_path)
        return index

    def _load_index(self) -> dict[str, Any]:
        joblib = self._import_joblib()
        index = joblib.load(self.index_path)
        if not isinstance(index, dict):
            raise ValueError("DailyMed index file was not a dictionary object.")
        return index

    def _load_documents(self) -> list[DailyMedDocument]:
        if not self.docs_path.exists():
            raise FileNotFoundError(
                "DailyMed docs path does not exist. Set DAILYMED_DOCS_PATH to a "
                "file or folder containing DailyMed text or JSON records."
            )

        if self.docs_path.is_file():
            return self._load_documents_from_file(self.docs_path)

        documents: list[DailyMedDocument] = []
        for path in sorted(self.docs_path.rglob("*")):
            if not path.is_file():
                continue
            documents.extend(self._load_documents_from_file(path))
        return documents

    def _load_documents_from_file(self, path: Path) -> list[DailyMedDocument]:
        suffix = path.suffix.lower()
        if suffix in {".txt", ".md"}:
            return self._docs_from_text_file(path)
        if suffix in {".json", ".jsonl"}:
            return self._docs_from_json_file(path)
        if suffix == ".csv":
            return self._docs_from_csv_file(path)
        if suffix == ".zip":
            return self._docs_from_zip_file(path)
        return []

    def _docs_from_text_file(self, path: Path) -> list[DailyMedDocument]:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            return []
        return self._chunk_document(
            DailyMedDocument(
                doc_id=path.stem,
                title=path.stem.replace("_", " "),
                text=text,
                source_path=str(path),
            )
        )

    def _docs_from_json_file(self, path: Path) -> list[DailyMedDocument]:
        text = path.read_text(encoding="utf-8", errors="ignore").strip()
        if not text:
            return []

        records: list[Any] = []
        if path.suffix.lower() == ".jsonl":
            for line in text.splitlines():
                line = line.strip()
                if not line:
                    continue
                try:
                    records.append(json.loads(line))
                except json.JSONDecodeError:
                    continue
        else:
            try:
                parsed = json.loads(text)
            except json.JSONDecodeError:
                return []
            if isinstance(parsed, list):
                records.extend(parsed)
            else:
                records.append(parsed)

        documents: list[DailyMedDocument] = []
        for index, record in enumerate(records):
            doc = self._doc_from_record(record, f"{path.stem}-{index}")
            if doc is None:
                continue
            doc = doc.__class__(
                doc_id=doc.doc_id,
                title=doc.title,
                text=doc.text,
                url=doc.url,
                source_path=str(path),
            )
            documents.extend(self._chunk_document(doc))
        return documents

    def _docs_from_csv_file(self, path: Path) -> list[DailyMedDocument]:
        import csv

        documents: list[DailyMedDocument] = []
        with path.open("r", encoding="utf-8", errors="ignore") as handle:
            reader = csv.DictReader(handle)
            for index, row in enumerate(reader):
                doc = self._doc_from_record(row, f"{path.stem}-{index}")
                if doc is None:
                    continue
                doc = doc.__class__(
                    doc_id=doc.doc_id,
                    title=doc.title,
                    text=doc.text,
                    url=doc.url,
                    source_path=str(path),
                )
                documents.extend(self._chunk_document(doc))
        return documents

    def _docs_from_zip_file(self, path: Path) -> list[DailyMedDocument]:
        documents: list[DailyMedDocument] = []
        try:
            with zipfile.ZipFile(path, "r") as handle:
                for info in handle.infolist():
                    if info.is_dir():
                        continue
                    if info.filename.startswith("__MACOSX"):
                        continue
                    suffix = Path(info.filename).suffix.lower()
                    try:
                        data = handle.read(info)
                    except KeyError:
                        continue
                    if suffix == ".xml":
                        documents.extend(
                            self._docs_from_xml_bytes(data, info.filename, path)
                        )
                    elif suffix in {".txt", ".md"}:
                        text = data.decode("utf-8", errors="ignore").strip()
                        if not text:
                            continue
                        doc = DailyMedDocument(
                            doc_id=f"{path.stem}:{Path(info.filename).stem}",
                            title=Path(info.filename).stem.replace("_", " "),
                            text=text,
                            source_path=str(path),
                        )
                        documents.extend(self._chunk_document(doc))
        except zipfile.BadZipFile:
            return []
        return documents

    def _docs_from_xml_bytes(
        self,
        data: bytes,
        entry_name: str,
        source_path: Path,
    ) -> list[DailyMedDocument]:
        try:
            root = ET.fromstring(data)
        except ET.ParseError:
            return []

        doc_id = self._extract_set_id(root) or f"{source_path.stem}:{Path(entry_name).stem}"
        title = self._extract_title(root) or Path(entry_name).stem.replace("_", " ")
        sections = self._extract_sections(root)
        if not sections:
            fallback = self._flatten_text(" ".join(root.itertext()))
            sections = [fallback] if fallback else []
        text = "\n".join(section for section in sections if section).strip()
        if not text:
            return []

        doc = DailyMedDocument(
            doc_id=str(doc_id),
            title=title,
            text=text,
            source_path=str(source_path),
        )
        return self._chunk_document(doc)

    def _extract_set_id(self, root: ET.Element) -> str | None:
        for elem in root.iter():
            if elem.tag.endswith("setId") and "root" in elem.attrib:
                value = elem.attrib.get("root")
                if value:
                    return value.strip()
        return None

    def _extract_title(self, root: ET.Element) -> str | None:
        for elem in root.iter():
            if elem.tag.endswith("title"):
                text = " ".join(elem.itertext()).strip()
                if text:
                    return text
        return None

    def _extract_sections(self, root: ET.Element) -> list[str]:
        sections: list[str] = []
        for section in root.iter():
            if not section.tag.endswith("section"):
                continue
            title_text = ""
            body_text = ""
            for child in section:
                if child.tag.endswith("title"):
                    title_text = " ".join(child.itertext()).strip()
                elif child.tag.endswith("text"):
                    body_text = " ".join(child.itertext()).strip()
            if title_text or body_text:
                sections.append(
                    f"{title_text}: {body_text}" if title_text and body_text else title_text or body_text
                )
        return sections

    def _doc_from_record(self, record: Any, fallback_id: str) -> DailyMedDocument | None:
        if record is None:
            return None

        title = self._first_string(
            record,
            [
                "title",
                "drug_name",
                "name",
                "brand_name",
                "generic_name",
            ],
        )
        url = self._first_string(record, ["url", "link", "source_url"])
        doc_id = self._first_string(record, ["set_id", "spl_id", "id"]) or fallback_id

        sections = self._collect_sections(
            record,
            [
                "indications_and_usage",
                "indications",
                "purpose",
                "dosage_and_administration",
                "warnings",
                "ask_doctor",
                "ask_doctor_or_pharmacist",
                "contraindications",
                "adverse_reactions",
                "active_ingredient",
                "inactive_ingredient",
                "other_information",
                "stop_use",
            ],
        )
        if not sections:
            flattened = self._flatten_text(record)
            sections = [flattened] if flattened else []

        text = "\n".join(section for section in sections if section).strip()
        if not text:
            return None

        return DailyMedDocument(
            doc_id=str(doc_id),
            title=title or str(doc_id),
            text=text,
            url=url,
        )

    def _collect_sections(self, record: Any, keys: list[str]) -> list[str]:
        sections: list[str] = []
        if isinstance(record, dict):
            for key in keys:
                value = record.get(key)
                section = self._flatten_text(value)
                if section:
                    sections.append(section)
        return sections

    def _flatten_text(self, value: Any) -> str:
        if value is None:
            return ""
        if isinstance(value, str):
            return value.strip()
        if isinstance(value, dict):
            parts: list[str] = []
            for key, item in value.items():
                text = self._flatten_text(item)
                if not text:
                    continue
                parts.append(f"{key}: {text}")
            return "\n".join(parts).strip()
        if isinstance(value, list):
            parts = [self._flatten_text(item) for item in value]
            return "\n".join(part for part in parts if part).strip()
        return str(value).strip()

    def _chunk_document(self, doc: DailyMedDocument) -> list[DailyMedDocument]:
        text = doc.text
        if len(text) <= self.max_chars:
            return [doc]

        chunks: list[DailyMedDocument] = []
        overlap = min(200, max(self.max_chars // 5, 0))
        start = 0
        chunk_index = 0
        while start < len(text):
            end = min(len(text), start + self.max_chars)
            chunk_text = text[start:end].strip()
            if chunk_text:
                chunks.append(
                    DailyMedDocument(
                        doc_id=f"{doc.doc_id}-chunk{chunk_index}",
                        title=doc.title,
                        text=chunk_text,
                        url=doc.url,
                        source_path=doc.source_path,
                    )
                )
                chunk_index += 1
            if end >= len(text):
                break
            start = max(end - overlap, 0)
        return chunks

    def _first_string(self, record: Any, keys: list[str]) -> str | None:
        if not isinstance(record, dict):
            return None
        for key in keys:
            value = record.get(key)
            if isinstance(value, str) and value.strip():
                return value.strip()
        return None

    def _get_embedder(self) -> Any:
        if self.embedding_model_name in self._embedder_cache:
            return self._embedder_cache[self.embedding_model_name]

        sentence_transformers = self._import_sentence_transformers()
        try:
            embedder = sentence_transformers.SentenceTransformer(
                self.embedding_model_name,
                local_files_only=self.local_files_only,
            )
        except Exception as exc:
            raise ValueError(
                "DailyMed embedding model was not available locally. "
                "Cache the model or set DAILYMED_LOCAL_FILES_ONLY=false to allow "
                "downloads."
            ) from exc

        self._embedder_cache[self.embedding_model_name] = embedder
        return embedder

    def _import_sentence_transformers(self) -> Any:
        import sentence_transformers

        return sentence_transformers

    def _import_numpy(self) -> Any:
        import numpy as np

        return np

    def _import_joblib(self) -> Any:
        import joblib

        return joblib
