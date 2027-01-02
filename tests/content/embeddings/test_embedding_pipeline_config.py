import pytest

from memory_vault.content.embeddings import EmbeddingPipelineConfig


def test_pipeline_config_defaults() -> None:
    config = EmbeddingPipelineConfig()
    assert config.batch_size == 32
    assert config.request_timeout_seconds == 30.0
    assert config.max_retries == 2
    assert config.retry_base_delay_seconds == 1.0
    assert config.retry_max_delay_seconds == 30.0
    assert config.max_concurrency == 1
    assert config.max_input_chars == 8000


def test_pipeline_config_accepts_boundaries() -> None:
    config = EmbeddingPipelineConfig(
        batch_size=256,
        request_timeout_seconds=600.0,
        max_retries=5,
        retry_base_delay_seconds=60.0,
        retry_max_delay_seconds=300.0,
        max_concurrency=64,
        max_input_chars=32000,
    )
    assert config.request_timeout_seconds == 600.0
    assert config.retry_max_delay_seconds == 300.0

    equal_delays = EmbeddingPipelineConfig(
        retry_base_delay_seconds=5,
        retry_max_delay_seconds=5,
    )
    assert equal_delays.retry_max_delay_seconds == 5

    assert EmbeddingPipelineConfig(batch_size=1, max_retries=0, max_concurrency=1).batch_size == 1
    assert EmbeddingPipelineConfig(max_input_chars=1).max_input_chars == 1


@pytest.mark.parametrize(
    "kwargs",
    [
        {"request_timeout_seconds": 0},
        {"request_timeout_seconds": -1},
        {"request_timeout_seconds": 600.1},
        {"request_timeout_seconds": float("nan")},
        {"request_timeout_seconds": float("inf")},
        {"request_timeout_seconds": float("-inf")},
        {"request_timeout_seconds": True},
        {"request_timeout_seconds": False},
        {"request_timeout_seconds": "30"},
        {"retry_base_delay_seconds": 0},
        {"retry_base_delay_seconds": -1},
        {"retry_base_delay_seconds": 60.1},
        {"retry_base_delay_seconds": float("nan")},
        {"retry_base_delay_seconds": float("inf")},
        {"retry_base_delay_seconds": float("-inf")},
        {"retry_base_delay_seconds": True},
        {"retry_max_delay_seconds": 0},
        {"retry_max_delay_seconds": -1},
        {"retry_max_delay_seconds": 300.1},
        {"retry_max_delay_seconds": float("nan")},
        {"retry_max_delay_seconds": float("inf")},
        {"retry_max_delay_seconds": float("-inf")},
        {"retry_max_delay_seconds": True},
        {"retry_base_delay_seconds": 10.0, "retry_max_delay_seconds": 5.0},
        {"batch_size": 0},
        {"batch_size": 257},
        {"batch_size": True},
        {"max_retries": -1},
        {"max_retries": 6},
        {"max_retries": True},
        {"max_concurrency": 0},
        {"max_concurrency": 65},
        {"max_concurrency": True},
        {"max_input_chars": 0},
        {"max_input_chars": 32001},
        {"max_input_chars": True},
    ],
)
def test_pipeline_config_rejects_invalid_values(kwargs: dict[str, object]) -> None:
    with pytest.raises(ValueError):
        EmbeddingPipelineConfig(**kwargs)  # type: ignore[arg-type]
