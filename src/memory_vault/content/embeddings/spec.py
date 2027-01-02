"""Embedding model/spec identity contracts."""

import hashlib
import json
from dataclasses import dataclass


@dataclass(frozen=True, slots=True)
class EmbeddingSpec:
    provider: str = "deterministic"
    model: str = "deterministic-v1"
    dimensions: int = 384
    model_revision: str | None = None
    model_quantization: str | None = None

    def __post_init__(self) -> None:
        if not isinstance(self.provider, str) or not (1 <= len(self.provider) <= 64):
            raise ValueError("provider must be a non-empty string of at most 64 characters")
        if not isinstance(self.model, str) or not (1 <= len(self.model) <= 128):
            raise ValueError("model must be a non-empty string of at most 128 characters")
        if (
            not isinstance(self.dimensions, int)
            or isinstance(self.dimensions, bool)
            or not (1 <= self.dimensions <= 16000)
        ):
            raise ValueError("dimensions must be an integer between 1 and 16000")
        if self.model_revision is not None and (
            not isinstance(self.model_revision, str) or not (1 <= len(self.model_revision) <= 128)
        ):
            raise ValueError(
                "model_revision must be None or a non-empty string of at most 128 characters"
            )
        if self.model_quantization is not None and (
            not isinstance(self.model_quantization, str)
            or not (1 <= len(self.model_quantization) <= 32)
        ):
            raise ValueError(
                "model_quantization must be None or a non-empty string of at most 32 characters"
            )
        if len(self.canonical_model) > 128:
            raise ValueError("canonical model identifier must be at most 128 characters")

    @property
    def canonical_model(self) -> str:
        canonical = self.model
        if self.model_revision is not None:
            canonical += f"@{self.model_revision}"
        if self.model_quantization is not None:
            canonical += f"#{self.model_quantization}"
        return canonical

    @property
    def spec_hash(self) -> str:
        identity = {
            "dimensions": self.dimensions,
            "model": self.canonical_model,
            "provider": self.provider,
        }
        canonical = json.dumps(identity, sort_keys=True, separators=(",", ":"))
        return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


DEFAULT_EMBEDDING_SPEC = EmbeddingSpec()
