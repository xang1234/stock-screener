"""Shared embedding primitives for theme extraction and consolidation flows."""
from __future__ import annotations

import importlib.util
import hashlib
import json
import logging
from datetime import datetime
from typing import Optional

import numpy as np
from sqlalchemy import or_
from sqlalchemy.orm import Session

from ..models.theme import ThemeCluster, ThemeEmbedding

logger = logging.getLogger(__name__)

SENTENCE_TRANSFORMERS_AVAILABLE = importlib.util.find_spec("sentence_transformers") is not None
SentenceTransformer = None
_ENCODER_CACHE: dict[str, object | None] = {}
_ENCODER_CACHE_MISS = object()
# The API process turns this off while it serves (main.lifespan): requests read
# stored embeddings and never load a model, which would stay cached for the
# life of the worker.
_live_encoding = True


def set_live_encoding(enabled: bool) -> None:
    global _live_encoding
    _live_encoding = enabled


def is_live_encoding_enabled() -> bool:
    return _live_encoding


def release_encoders() -> None:
    """Drop this process's cached models once a batch embedding job is done."""
    _ENCODER_CACHE.clear()


class ThemeEmbeddingEngine:
    """Shared embedding model wrapper + vector math helpers."""

    def __init__(self, model_name: str):
        self.model_name = model_name
        self._encoder = None

    def get_encoder(self):
        if not SENTENCE_TRANSFORMERS_AVAILABLE or not _live_encoding:
            return None
        if self._encoder is not None:
            return self._encoder

        cached_encoder = _ENCODER_CACHE.get(self.model_name, _ENCODER_CACHE_MISS)
        if cached_encoder is not _ENCODER_CACHE_MISS:
            self._encoder = cached_encoder
            return self._encoder

        global SentenceTransformer
        try:
            if SentenceTransformer is None:
                from sentence_transformers import SentenceTransformer as _SentenceTransformer

                SentenceTransformer = _SentenceTransformer
            self._encoder = SentenceTransformer(self.model_name, device="cpu")
            _ENCODER_CACHE[self.model_name] = self._encoder
            return self._encoder
        except Exception as exc:
            logger.warning("Embedding encoder unavailable for model %s: %s", self.model_name, exc)
            self._encoder = None
            return None

    def encode(self, text: str) -> Optional[np.ndarray]:
        vectors = self.encode_many([text], batch_size=32, normalize_embeddings=True)
        if vectors is None or len(vectors) == 0:
            return None
        return np.asarray(vectors[0], dtype=np.float32)

    def encode_many(
        self,
        texts: list[str],
        *,
        batch_size: int = 32,
        normalize_embeddings: bool = True,
    ) -> Optional[np.ndarray]:
        encoder = self.get_encoder()
        if encoder is None:
            return None
        if not texts:
            return np.empty((0, 0), dtype=np.float32)
        try:
            vectors = encoder.encode(
                texts,
                batch_size=batch_size,
                convert_to_numpy=True,
                normalize_embeddings=normalize_embeddings,
            )
            return np.atleast_2d(np.asarray(vectors, dtype=np.float32))
        except Exception as exc:
            logger.warning("Failed to encode embedding batch for model %s: %s", self.model_name, exc)
            return None

    @staticmethod
    def cosine_similarity(left: np.ndarray, right: np.ndarray) -> float:
        left_norm = np.linalg.norm(left)
        right_norm = np.linalg.norm(right)
        if left_norm == 0 or right_norm == 0:
            return 0.0
        return float(np.dot(left, right) / (left_norm * right_norm))

    @staticmethod
    def cosine_similarities(vector: np.ndarray, matrix: np.ndarray) -> np.ndarray:
        """Cosine similarity of ``vector`` to each row of ``matrix``; 0 where a norm is 0."""
        norms = np.linalg.norm(matrix, axis=1) * np.linalg.norm(vector)
        dots = matrix @ vector
        return np.divide(dots, norms, out=np.zeros_like(dots), where=norms != 0)

    @staticmethod
    def serialize(vector: np.ndarray) -> str:
        return json.dumps(vector.tolist())

    @staticmethod
    def deserialize(payload: str | None) -> Optional[np.ndarray]:
        if not payload:
            return None
        try:
            vector = np.array(json.loads(payload), dtype=np.float32)
        except Exception:
            return None
        # Only a non-empty, finite 1-D vector can be scored; anything else reads as missing.
        if vector.ndim != 1 or not vector.size or not np.isfinite(vector).all():
            return None
        return vector


class ThemeEmbeddingRepository:
    """Shared persistence/read helpers for theme embeddings."""

    def __init__(self, db: Session):
        self.db = db

    @staticmethod
    def build_theme_text(theme: ThemeCluster) -> str:
        parts = [theme.name]
        if theme.aliases and isinstance(theme.aliases, list):
            aliases = [str(alias) for alias in theme.aliases if str(alias).strip()]
            if aliases:
                parts.append(f"Also known as: {', '.join(aliases)}")
        if theme.description:
            parts.append(theme.description)
        if theme.category:
            parts.append(f"Category: {theme.category}")
        return " | ".join(parts)

    @staticmethod
    def _normalized_aliases(theme: ThemeCluster) -> list[str]:
        if not theme.aliases or not isinstance(theme.aliases, list):
            return []
        aliases = [str(alias).strip() for alias in theme.aliases if str(alias).strip()]
        return sorted(dict.fromkeys(aliases))

    @classmethod
    def build_theme_fingerprint_payload(cls, theme: ThemeCluster) -> dict:
        """Canonical payload for content hash comparisons."""
        return {
            "canonical_key": (theme.canonical_key or "").strip(),
            "display_name": (theme.display_name or "").strip(),
            "name": (theme.name or "").strip(),
            "aliases": cls._normalized_aliases(theme),
            "description": (theme.description or "").strip(),
            "category": (theme.category or "").strip(),
            "pipeline": (theme.pipeline or "technical").strip(),
        }

    @classmethod
    def build_theme_content_hash(cls, theme: ThemeCluster) -> str:
        payload = cls.build_theme_fingerprint_payload(theme)
        canonical_json = json.dumps(payload, sort_keys=True, separators=(",", ":"), ensure_ascii=True)
        return hashlib.sha256(canonical_json.encode("utf-8")).hexdigest()

    def get_for_cluster(self, theme_cluster_id: int) -> Optional[ThemeEmbedding]:
        return self.db.query(ThemeEmbedding).filter(
            ThemeEmbedding.theme_cluster_id == theme_cluster_id
        ).first()

    def get_by_cluster_ids(
        self,
        cluster_ids: list[int],
        *,
        embedding_model: str | None = None,
        freshness_cutoff: datetime | None = None,
        model_version: str | None = None,
        include_stale: bool = False,
    ) -> dict[int, ThemeEmbedding]:
        if not cluster_ids:
            return {}
        query = self.db.query(ThemeEmbedding).filter(ThemeEmbedding.theme_cluster_id.in_(cluster_ids))
        if embedding_model:
            query = query.filter(ThemeEmbedding.embedding_model == embedding_model)
        if model_version:
            query = query.filter(ThemeEmbedding.model_version == model_version)
        if freshness_cutoff:
            query = query.filter(or_(ThemeEmbedding.updated_at.is_(None), ThemeEmbedding.updated_at >= freshness_cutoff))
        if not include_stale:
            query = query.filter(or_(ThemeEmbedding.is_stale.is_(False), ThemeEmbedding.is_stale.is_(None)))
        rows = query.all()
        return {row.theme_cluster_id: row for row in rows}

    def list_all(self) -> list[ThemeEmbedding]:
        return self.db.query(ThemeEmbedding).all()

    def upsert_for_theme(
        self,
        theme: ThemeCluster,
        *,
        embedding_json: str,
        embedding_text: str,
        embedding_model: str,
        content_hash: str,
        model_version: str,
        is_stale: bool = False,
    ) -> ThemeEmbedding:
        existing = self.get_for_cluster(theme.id)
        if existing:
            existing.embedding = embedding_json
            existing.embedding_text = embedding_text
            existing.embedding_model = embedding_model
            existing.content_hash = content_hash
            existing.model_version = model_version
            existing.is_stale = is_stale
            existing.updated_at = datetime.utcnow()
            return existing

        record = ThemeEmbedding(
            theme_cluster_id=theme.id,
            embedding=embedding_json,
            embedding_model=embedding_model,
            embedding_text=embedding_text,
            content_hash=content_hash,
            model_version=model_version,
            is_stale=is_stale,
        )
        self.db.add(record)
        return record

    @staticmethod
    def embedding_needs_refresh(
        existing: ThemeEmbedding | None,
        *,
        content_hash: str,
        embedding_model: str,
        model_version: str,
    ) -> bool:
        if existing is None:
            return True
        if bool(existing.is_stale):
            return True
        if (existing.content_hash or "") != content_hash:
            return True
        if (existing.embedding_model or "") != embedding_model:
            return True
        if (existing.model_version or "") != model_version:
            return True
        return False
