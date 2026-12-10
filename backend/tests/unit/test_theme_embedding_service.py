from __future__ import annotations

import numpy as np
import pytest

import app.services.theme_embedding_service as theme_embedding_service


class _FakeSentenceTransformer:
    init_calls: list[tuple[str, str]] = []

    def __init__(self, model_name: str, device: str = "cpu"):
        self.model_name = model_name
        self.device = device
        type(self).init_calls.append((model_name, device))

    def encode(
        self,
        payload,
        *,
        convert_to_numpy: bool = True,
        batch_size: int | None = None,
        normalize_embeddings: bool = False,
    ):
        if isinstance(payload, str):
            vector = np.array([float(len(payload)), 1.0], dtype=np.float32)
            if normalize_embeddings:
                vector = vector / np.linalg.norm(vector)
            return vector

        rows = []
        for item in payload:
            vector = np.array([float(len(item)), 1.0], dtype=np.float32)
            if normalize_embeddings:
                vector = vector / np.linalg.norm(vector)
            rows.append(vector)
        return np.vstack(rows)


def test_get_encoder_reuses_process_local_instance_per_model(monkeypatch):
    _FakeSentenceTransformer.init_calls.clear()
    monkeypatch.setattr(theme_embedding_service, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FakeSentenceTransformer)
    monkeypatch.setattr(theme_embedding_service, "_ENCODER_CACHE", {}, raising=False)

    first = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")
    second = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")

    first_encoder = first.get_encoder()
    second_encoder = second.get_encoder()

    assert first_encoder is second_encoder
    assert _FakeSentenceTransformer.init_calls == [("all-MiniLM-L6-v2", "cpu")]


def test_encode_many_preserves_order_and_normalizes_vectors(monkeypatch):
    _FakeSentenceTransformer.init_calls.clear()
    monkeypatch.setattr(theme_embedding_service, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FakeSentenceTransformer)
    monkeypatch.setattr(theme_embedding_service, "_ENCODER_CACHE", {}, raising=False)

    engine = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")

    assert hasattr(engine, "encode_many")
    vectors = engine.encode_many(["A", "LONGER"], batch_size=8)

    assert vectors.shape == (2, 2)
    assert np.allclose(np.linalg.norm(vectors, axis=1), 1.0)
    assert np.allclose(vectors[0], np.array([1.0, 1.0], dtype=np.float32) / np.sqrt(2.0))
    assert np.allclose(
        vectors[1],
        np.array([6.0, 1.0], dtype=np.float32) / np.linalg.norm(np.array([6.0, 1.0], dtype=np.float32)),
    )


def test_encode_delegates_with_batch_wrapper_defaults(monkeypatch):
    engine = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")
    seen: dict[str, object] = {}

    def _fake_encode_many(texts, *, batch_size, normalize_embeddings):
        seen["texts"] = texts
        seen["batch_size"] = batch_size
        seen["normalize_embeddings"] = normalize_embeddings
        return np.array([[1.0, 2.0]], dtype=np.float32)

    monkeypatch.setattr(engine, "encode_many", _fake_encode_many)

    vector = engine.encode("hello")

    assert np.allclose(vector, np.array([1.0, 2.0], dtype=np.float32))
    assert seen == {
        "texts": ["hello"],
        "batch_size": 32,
        "normalize_embeddings": True,
    }


def test_failed_encoder_load_does_not_poison_process_cache(monkeypatch):
    attempts = {"count": 0}

    class _FlakySentenceTransformer:
        def __init__(self, model_name: str, device: str = "cpu"):
            del model_name, device
            attempts["count"] += 1
            if attempts["count"] == 1:
                raise RuntimeError("temporary load failure")

    _FakeSentenceTransformer.init_calls.clear()
    monkeypatch.setattr(theme_embedding_service, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FlakySentenceTransformer)
    monkeypatch.setattr(theme_embedding_service, "_ENCODER_CACHE", {}, raising=False)

    first = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")
    assert first.get_encoder() is None
    assert theme_embedding_service._ENCODER_CACHE == {}

    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FakeSentenceTransformer)

    second = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")
    encoder = second.get_encoder()

    assert encoder is not None
    assert attempts["count"] == 1
    assert _FakeSentenceTransformer.init_calls == [("all-MiniLM-L6-v2", "cpu")]


def test_no_model_loads_while_live_encoding_is_off(monkeypatch):
    _FakeSentenceTransformer.init_calls.clear()
    monkeypatch.setattr(theme_embedding_service, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FakeSentenceTransformer)
    monkeypatch.setattr(theme_embedding_service, "_ENCODER_CACHE", {}, raising=False)

    theme_embedding_service.set_live_encoding(False)
    try:
        engine = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2")
        assert engine.get_encoder() is None
        assert engine.encode_many(["A"]) is None
    finally:
        theme_embedding_service.set_live_encoding(True)

    assert _FakeSentenceTransformer.init_calls == []


def test_release_encoders_makes_the_next_engine_load_a_fresh_model(monkeypatch):
    _FakeSentenceTransformer.init_calls.clear()
    monkeypatch.setattr(theme_embedding_service, "SENTENCE_TRANSFORMERS_AVAILABLE", True)
    monkeypatch.setattr(theme_embedding_service, "SentenceTransformer", _FakeSentenceTransformer)
    monkeypatch.setattr(theme_embedding_service, "_ENCODER_CACHE", {}, raising=False)

    first = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2").get_encoder()
    theme_embedding_service.release_encoders()
    second = theme_embedding_service.ThemeEmbeddingEngine("all-MiniLM-L6-v2").get_encoder()

    assert first is not second
    assert len(_FakeSentenceTransformer.init_calls) == 2


def test_stored_vectors_deserialize_as_float32():
    vector = theme_embedding_service.ThemeEmbeddingEngine.deserialize("[0.25, 0.5]")

    assert vector.dtype == np.float32
    assert vector.tolist() == [0.25, 0.5]


@pytest.mark.parametrize("payload", ["1", "[]", "[[0.5, 0.5]]", "[null, 1]", "[1e999, 1]", "not json"])
def test_a_stored_vector_that_is_not_a_finite_1d_array_reads_as_missing(payload):
    assert theme_embedding_service.ThemeEmbeddingEngine.deserialize(payload) is None
