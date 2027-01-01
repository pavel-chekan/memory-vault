import hashlib
import json
import re

import pytest

from memory_vault.content.chunking import (
    CHUNKING_SPECS,
    CURRENT_CHUNKING_SPEC,
    TOKENIZERS,
    ChunkingConfig,
    ChunkingSpec,
    RecursiveChunkingStrategy,
    TerminalChunkingError,
    WhitespaceTokenizer,
    build_strategy,
)


def test_chunking_config_defaults_and_bounds() -> None:
    config = ChunkingConfig()

    assert (config.target_tokens, config.max_tokens, config.overlap_tokens) == (
        400,
        600,
        50,
    )
    assert ChunkingConfig(target_tokens=10, max_tokens=10, overlap_tokens=0)
    assert ChunkingConfig(target_tokens=10, max_tokens=10, overlap_tokens=9)


@pytest.mark.parametrize(
    "kwargs",
    [
        {"target_tokens": 0},
        {"target_tokens": -1},
        {"target_tokens": 10, "max_tokens": 9},
        {"target_tokens": 10, "max_tokens": 10, "overlap_tokens": -1},
        {"target_tokens": 10, "max_tokens": 10, "overlap_tokens": 10},
        {"target_tokens": 10, "max_tokens": 10, "overlap_tokens": 11},
    ],
)
def test_chunking_config_rejects_invalid_values(kwargs: dict[str, int]) -> None:
    with pytest.raises(ValueError):
        ChunkingConfig(**kwargs)


def test_current_spec_identity_and_config_hash() -> None:
    spec = CURRENT_CHUNKING_SPEC

    assert spec.strategy_name == "recursive"
    assert spec.strategy_version == 1
    assert spec.tokenizer_name == "whitespace"
    assert spec.tokenizer_version == 1
    assert spec.config == ChunkingConfig()
    assert re.fullmatch(r"[0-9a-f]{64}", spec.config_hash)
    identity = {
        "strategy_name": "recursive",
        "strategy_version": 1,
        "tokenizer_name": "whitespace",
        "tokenizer_version": 1,
        "target_tokens": 400,
        "max_tokens": 600,
        "overlap_tokens": 50,
    }
    expected = hashlib.sha256(
        json.dumps(identity, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    assert spec.config_hash == expected
    assert ChunkingSpec().config_hash == expected


def test_config_hash_changes_with_every_identity_field() -> None:
    base = ChunkingSpec().config_hash
    variants = [
        ChunkingSpec(strategy_name="other"),
        ChunkingSpec(strategy_version=2),
        ChunkingSpec(tokenizer_name="other"),
        ChunkingSpec(tokenizer_version=2),
        ChunkingSpec(config=ChunkingConfig(target_tokens=401, max_tokens=600)),
        ChunkingSpec(config=ChunkingConfig(target_tokens=400, max_tokens=601)),
        ChunkingSpec(config=ChunkingConfig(overlap_tokens=49)),
    ]
    hashes = {base}
    for variant in variants:
        assert variant.config_hash != base
        hashes.add(variant.config_hash)
    assert len(hashes) == len(variants) + 1


def test_registries_contain_released_specs_and_tokenizers() -> None:
    assert CHUNKING_SPECS[("recursive", 1)] is CURRENT_CHUNKING_SPEC
    assert isinstance(TOKENIZERS[("whitespace", 1)], WhitespaceTokenizer)


def test_build_strategy_resolves_recursive_strategy() -> None:
    spec = ChunkingSpec(config=ChunkingConfig(target_tokens=10, max_tokens=20, overlap_tokens=2))

    strategy = build_strategy(spec)

    assert isinstance(strategy, RecursiveChunkingStrategy)
    assert strategy.name == "recursive"
    assert strategy.version == 1
    assert strategy.config == spec.config
    assert isinstance(strategy.tokenizer, WhitespaceTokenizer)
    assert strategy.tokenizer.name == "whitespace"


@pytest.mark.parametrize(
    "spec",
    [
        ChunkingSpec(strategy_name="unknown"),
        ChunkingSpec(strategy_version=99),
        ChunkingSpec(tokenizer_name="unknown"),
        ChunkingSpec(tokenizer_version=99),
    ],
)
def test_build_strategy_unknown_spec_is_terminal(spec: ChunkingSpec) -> None:
    with pytest.raises(TerminalChunkingError) as exc_info:
        build_strategy(spec)

    assert exc_info.value.code == "CHUNKING_SPEC_UNSUPPORTED"
