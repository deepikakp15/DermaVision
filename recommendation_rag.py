"""Extractive, source-cited recommendation retrieval.

Recommendations are only returned from curator-reviewed corpus records. This
module never generates treatment text from classifier outputs or embeddings.
"""

from __future__ import annotations

import json
import os
import sqlite3
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DEFAULT_INDEX = BASE_DIR / "data" / "ayurvedic_sources" / "recommendations.sqlite3"
DEFAULT_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
CONCERNS = {
    "acne": "Acne",
    "pigmentation": "Dark spots / pigmentation",
    "redness": "Redness",
    "wrinkles": "Wrinkles",
    "pores": "Pores",
}
EVIDENCE_TYPES = {
    "traditional_classical_text",
    "modern_clinical_research",
    "modern_safety_guidance",
}
NO_RECOMMENDATION = "No sufficiently supported recommendation found."


class Encoder(Protocol):
    def encode(self, texts: list[str], **kwargs: Any) -> Any: ...


def _json_metadata(row: dict[str, Any]) -> str:
    return json.dumps(row, ensure_ascii=False, sort_keys=True)


def chunk_passage(text: str, max_words: int = 180, overlap: int = 30) -> list[str]:
    """Split source text on whitespace while retaining an overlapping context."""
    words = text.split()
    if max_words < 1 or overlap < 0 or overlap >= max_words:
        raise ValueError("Chunk size and overlap are invalid.")
    chunks = []
    step = max_words - overlap
    for start in range(0, len(words), step):
        chunk = " ".join(words[start : start + max_words]).strip()
        if chunk:
            chunks.append(chunk)
        if start + max_words >= len(words):
            break
    return chunks


def _validate_record(record: dict[str, Any], line_number: int) -> None:
    required = (
        "text",
        "source_title",
        "edition",
        "reference",
        "source_url",
        "evidence_type",
        "concerns",
        "safety_cautions",
    )
    missing = [field for field in required if field not in record]
    if missing:
        raise ValueError(f"Corpus row {line_number} is missing: {', '.join(missing)}")
    if not isinstance(record["text"], str) or not record["text"].strip():
        raise ValueError(f"Corpus row {line_number} has no source text.")
    if record["evidence_type"] not in EVIDENCE_TYPES:
        raise ValueError(f"Corpus row {line_number} has an unsupported evidence type.")
    if not isinstance(record["concerns"], list) or not set(record["concerns"]).issubset(CONCERNS):
        raise ValueError(f"Corpus row {line_number} has unsupported concern tags.")
    if not isinstance(record["safety_cautions"], list) or not all(
        isinstance(item, str) and item.strip() for item in record["safety_cautions"]
    ):
        raise ValueError(f"Corpus row {line_number} needs documented safety cautions.")
    if not isinstance(record["source_url"], str) or not record["source_url"].startswith(("https://", "http://")):
        raise ValueError(f"Corpus row {line_number} needs an HTTP source URL.")
    rec = record.get("reviewed_recommendation")
    if rec is not None and (
        not isinstance(rec, str)
        or not rec.strip()
        or record.get("recommendation_review_status") != "approved"
        or not record["safety_cautions"]
        or record.get("safety_review_status") != "approved"
        or not isinstance(record.get("safety_evidence"), list)
        or not record.get("safety_evidence")
    ):
        raise ValueError(
            f"Corpus row {line_number} recommendations require approved recommendation and safety review, safety evidence, and documented cautions."
        )
    if rec is not None:
        for safety_source in record["safety_evidence"]:
            if (
                not isinstance(safety_source, dict)
                or not all(safety_source.get(key) for key in ("text", "source_title", "edition", "source_url"))
                or safety_source.get("evidence_type") not in {
                    "modern_clinical_research",
                    "modern_safety_guidance",
                }
                or not str(safety_source["source_url"]).startswith(("https://", "http://"))
            ):
                raise ValueError(
                    f"Corpus row {line_number} has invalid safety evidence; safety sources must be cited modern evidence."
                )


def _load_encoder(model_name: str | None = None) -> Encoder:
    try:
        from sentence_transformers import SentenceTransformer
    except ImportError as exc:
        raise RuntimeError(
            "RAG embeddings are unavailable. Install requirements-rag.txt and index the approved corpus."
        ) from exc
    return SentenceTransformer(model_name or os.getenv("DERMAVISION_RAG_EMBEDDING_MODEL", DEFAULT_MODEL))


def build_index(
    corpus_path: Path,
    index_path: Path = DEFAULT_INDEX,
    *,
    encoder: Encoder | None = None,
    model_name: str | None = None,
    max_words: int = 180,
    overlap: int = 30,
) -> int:
    """Index reviewed JSONL passages in a lightweight SQLite vector store."""
    if not corpus_path.is_file():
        raise FileNotFoundError(f"Recommendation corpus not found: {corpus_path}")
    rows: list[tuple[str, dict[str, Any]]] = []
    for line_number, line in enumerate(corpus_path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        record = json.loads(line)
        if not isinstance(record, dict):
            raise ValueError(f"Corpus row {line_number} must be a JSON object.")
        _validate_record(record, line_number)
        for chunk in chunk_passage(record["text"], max_words, overlap):
            rows.append((chunk, record))
    index_path.parent.mkdir(parents=True, exist_ok=True)
    if not rows:
        with sqlite3.connect(index_path) as connection:
            connection.execute(
                "CREATE TABLE IF NOT EXISTS passages (id INTEGER PRIMARY KEY, text TEXT NOT NULL, embedding BLOB NOT NULL, metadata TEXT NOT NULL)"
            )
            connection.execute("DELETE FROM passages")
        return 0
    embedder = encoder or _load_encoder(model_name)
    vectors = np.asarray(
        embedder.encode([text for text, _ in rows], normalize_embeddings=True),
        dtype=np.float32,
    )
    if vectors.ndim != 2 or vectors.shape[0] != len(rows) or not np.isfinite(vectors).all():
        raise ValueError("Embedding model returned an invalid vector matrix.")
    with sqlite3.connect(index_path) as connection:
        connection.execute(
            "CREATE TABLE IF NOT EXISTS passages (id INTEGER PRIMARY KEY, text TEXT NOT NULL, embedding BLOB NOT NULL, metadata TEXT NOT NULL)"
        )
        connection.execute("DELETE FROM passages")
        connection.executemany(
            "INSERT INTO passages(text, embedding, metadata) VALUES (?, ?, ?)",
            [
                (text, vector.tobytes(), _json_metadata(record))
                for (text, record), vector in zip(rows, vectors, strict=True)
            ],
        )
        connection.execute("CREATE INDEX IF NOT EXISTS passages_id ON passages(id)")
    return len(rows)


class RecommendationService:
    def __init__(
        self,
        index_path: Path = DEFAULT_INDEX,
        *,
        encoder: Encoder | None = None,
        model_name: str | None = None,
    ) -> None:
        self.index_path = index_path
        self.encoder = encoder
        self.model_name = model_name

    def capabilities(self) -> dict[str, Any]:
        indexed = 0
        if self.index_path.is_file():
            try:
                with sqlite3.connect(self.index_path) as connection:
                    indexed = connection.execute("SELECT COUNT(*) FROM passages").fetchone()[0]
            except sqlite3.Error:
                return {"available": False, "indexed_passages": 0, "reason": "The recommendation index is unreadable."}
        if indexed == 0:
            return {
                "available": False,
                "indexed_passages": 0,
                "reason": "No approved source passages are indexed. Add a verified, licensed corpus and run the indexer.",
                "concerns": CONCERNS,
            }
        return {"available": True, "indexed_passages": indexed, "reason": None, "concerns": CONCERNS}

    def recommend(self, concern: str, top_k: int = 5) -> dict[str, Any]:
        if concern not in CONCERNS:
            raise ValueError("Unsupported concern.")
        capability = self.capabilities()
        if not capability["available"]:
            return {
                "status": "unavailable_source",
                "concern": concern,
                "concern_label": CONCERNS[concern],
                "message": capability["reason"],
                "recommendations": [],
                "supporting_passages": [],
            }
        if self.encoder is None:
            self.encoder = _load_encoder(self.model_name)
        query = f"Traditional or clinical skin care information for {CONCERNS[concern]}"
        query_vector = np.asarray(
            self.encoder.encode([query], normalize_embeddings=True), dtype=np.float32
        )
        with sqlite3.connect(self.index_path) as connection:
            stored = connection.execute("SELECT text, embedding, metadata FROM passages").fetchall()
        candidates = []
        for text, blob, raw_metadata in stored:
            metadata = json.loads(raw_metadata)
            if concern not in metadata.get("concerns", []):
                continue
            vector = np.frombuffer(blob, dtype=np.float32)
            if vector.shape != query_vector[0].shape:
                continue
            candidates.append((float(np.dot(query_vector[0], vector)), text, metadata))
        candidates.sort(key=lambda row: row[0], reverse=True)
        def format_passage(text: str, metadata: dict[str, Any]) -> dict[str, Any]:
            return {
                "text": text,
                "source_title": metadata["source_title"],
                "edition": metadata["edition"],
                "translator": metadata.get("translator"),
                "reference": metadata["reference"],
                "page": metadata.get("page"),
                "source_url": metadata["source_url"],
                "evidence_type": metadata["evidence_type"],
                "safety_cautions": metadata["safety_cautions"],
            }
        passages = [
            format_passage(text, metadata)
            for _, text, metadata in candidates[: max(1, min(top_k, 10))]
        ]
        reviewed = []
        seen_recommendations = set()
        for _, text, metadata in candidates:
            recommendation = metadata.get("reviewed_recommendation")
            key = (metadata.get("source_title"), metadata.get("reference"), recommendation)
            if (
                recommendation
                and metadata.get("recommendation_review_status") == "approved"
                and key not in seen_recommendations
            ):
                seen_recommendations.add(key)
                reviewed.append((metadata, text))
        if not reviewed:
            return {
                "status": "insufficient_evidence",
                "concern": concern,
                "concern_label": CONCERNS[concern],
                "message": NO_RECOMMENDATION,
                "recommendations": [],
                "supporting_passages": passages,
            }
        recommendation_rows = []
        for metadata, text in reviewed[:3]:
            recommendation_rows.append(
                {
                    "text": metadata["reviewed_recommendation"],
                    "evidence_type": metadata["evidence_type"],
                    "supporting_passages": [format_passage(text, metadata)],
                    "safety_cautions": metadata["safety_cautions"],
                    "safety_evidence": metadata["safety_evidence"],
                }
            )
        return {
            "status": "supported",
            "concern": concern,
            "concern_label": CONCERNS[concern],
            "message": None,
            "recommendations": recommendation_rows,
            "supporting_passages": passages,
        }


@lru_cache(maxsize=1)
def get_recommendation_service() -> RecommendationService:
    index = Path(os.getenv("DERMAVISION_RAG_INDEX", str(DEFAULT_INDEX))).expanduser()
    return RecommendationService(index, model_name=os.getenv("DERMAVISION_RAG_EMBEDDING_MODEL"))
