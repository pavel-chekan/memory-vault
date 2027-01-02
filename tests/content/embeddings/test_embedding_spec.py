import hashlib
import json

import pytest

from memory_vault.content.embeddings import (
    DEFAULT_EMBEDDING_SPEC,
    EmbeddingSpec,
)


def test_default_spec_is_byte_compatible() -> None:
    spec = DEFAULT_EMBEDDING_SPEC
    assert spec.provider == "deterministic"
    assert spec.model == "deterministic-v1"
    assert spec.dimensions == 384
    assert spec.model_revision is None
    assert spec.model_quantization is None
    assert spec.canonical_model == "deterministic-v1"
    expected = hashlib.sha256(
        json.dumps(
            {
                "dimensions": 384,
                "model": "deterministic-v1",
                "provider": "deterministic",
            },
            sort_keys=True,
            separators=(",", ":"),
        ).encode("utf-8")
    ).hexdigest()
    assert spec.spec_hash == expected


def test_canonical_model_format_with_revision_and_quantization() -> None:
    assert EmbeddingSpec(model="m", model_revision="r1").canonical_model == "m@r1"
    assert EmbeddingSpec(model="m", model_quantization="q8").canonical_model == "m#q8"
    spec = EmbeddingSpec(model="m", model_revision="r1", model_quantization="q8")
    assert spec.canonical_model == "m@r1#q8"


@pytest.mark.parametrize(
    "overrides",
    [
        {"provider": "deterministic", "model": "m"},
        {"provider": "other", "model": "m"},
        {"provider": "deterministic", "model": "other"},
        {"provider": "deterministic", "model": "m", "dimensions": 3},
        {"provider": "deterministic", "model": "m", "model_revision": "r"},
        {"provider": "deterministic", "model": "m", "model_quantization": "q"},
        {
            "provider": "deterministic",
            "model": "m",
            "model_revision": "r",
            "model_quantization": "q",
        },
    ],
)
def test_spec_hash_changes_with_every_identity_field(overrides: dict[str, object]) -> None:
    base = EmbeddingSpec(provider="p", model="m", dimensions=2)
    candidate = EmbeddingSpec(**overrides)  # type: ignore[arg-type]
    if (
        candidate.provider,
        candidate.canonical_model,
        candidate.dimensions,
    ) == (base.provider, base.canonical_model, base.dimensions):
        assert candidate.spec_hash == base.spec_hash
    else:
        assert candidate.spec_hash != base.spec_hash


def test_spec_hash_is_deterministic() -> None:
    spec = EmbeddingSpec(provider="p", model="m", dimensions=7)
    other = EmbeddingSpec(provider="p", model="m", dimensions=7)
    assert spec.spec_hash == other.spec_hash
    assert len(spec.spec_hash) == 64
    assert spec.spec_hash == spec.spec_hash.lower()


@pytest.mark.parametrize(
    "kwargs",
    [
        {"provider": ""},
        {"provider": "x" * 65},
        {"model": ""},
        {"model": "x" * 129},
        {"dimensions": 0},
        {"dimensions": -1},
        {"dimensions": 16001},
        {"dimensions": True},
        {"model_revision": ""},
        {"model_revision": "x" * 129},
        {"model_quantization": ""},
        {"model_quantization": "x" * 33},
        {"model": "x" * 128, "model_revision": "r"},
        {"model": "x" * 120, "model_revision": "r" * 8, "dimensions": 2},
    ],
)
def test_spec_validation_rejects_out_of_bounds(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        EmbeddingSpec(**kwargs)  # type: ignore[arg-type]


def test_error_pickling_preserves_code_and_retry_after() -> None:
    import pickle

    from memory_vault.content.embeddings import (
        EmbeddingRateLimitError,
        TerminalEmbeddingError,
    )

    picked = pickle.loads(pickle.dumps(EmbeddingRateLimitError("limited", retry_after_seconds=2.5)))
    assert isinstance(picked, EmbeddingRateLimitError)
    assert picked.code == "EMBEDDING_RATE_LIMITED"
    assert picked.message == "limited"
    assert picked.retry_after_seconds == 2.5
    assert str(picked) == "EMBEDDING_RATE_LIMITED: limited"

    custom = pickle.loads(pickle.dumps(TerminalEmbeddingError("bad", code="CUSTOM")))
    assert custom.code == "CUSTOM"
    assert custom.message == "bad"


@pytest.mark.parametrize(
    "kwargs",
    [
        {"batch_size": 0},
        {"batch_size": 257},
        {"batch_size": True},
        {"request_timeout_seconds": 0},
        {"max_retries": -1},
        {"max_retries": 6},
        {"max_retries": True},
        {"retry_base_delay_seconds": 0},
        {"retry_max_delay_seconds": 0},
        {"retry_base_delay_seconds": 2.0, "retry_max_delay_seconds": 1.0},
        {"max_concurrency": 0},
        {"max_concurrency": 65},
        {"max_input_chars": 0},
        {"max_input_chars": 32001},
    ],
)
def test_pipeline_config_validation_rejects_out_of_bounds(kwargs: dict[str, object]) -> None:
    from memory_vault.content.embeddings import EmbeddingPipelineConfig

    with pytest.raises(ValueError):
        EmbeddingPipelineConfig(**kwargs)  # type: ignore[arg-type]
