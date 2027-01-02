"""OpenAI-compatible HTTP embedding provider.

Only this module imports ``httpx``; the package ``__init__`` deliberately does
not import it so pure-domain consumers never pull in an HTTP client.
"""

import math
from collections.abc import Sequence
from typing import Any

import httpx
from pydantic import SecretStr

from memory_vault.content.embeddings.errors import (
    EmbeddingInvalidResponseError,
    EmbeddingProviderRejectedError,
    EmbeddingRateLimitError,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
)
from memory_vault.content.embeddings.instructions import QueryInstruction
from memory_vault.content.embeddings.protocol import EmbeddingPurpose
from memory_vault.content.embeddings.spec import EmbeddingSpec


def _parse_retry_after(value: str | None) -> float | None:
    if value is None:
        return None
    try:
        seconds = float(value)
    except TypeError, ValueError:
        return None
    if not math.isfinite(seconds) or seconds <= 0:
        return None
    return seconds


def _reject_index(value: object) -> int:
    if not isinstance(value, int) or isinstance(value, bool):
        raise EmbeddingInvalidResponseError("embedding response has a non-integer index")
    return value


class OpenAICompatibleEmbeddingProvider:
    def __init__(
        self,
        spec: EmbeddingSpec,
        *,
        base_url: str,
        api_key: SecretStr | None = None,
        api_model: str | None = None,
        query_instruction: QueryInstruction | None = None,
        request_timeout_seconds: float = 30.0,
        transport: httpx.AsyncBaseTransport | None = None,
    ) -> None:
        self._spec = spec
        self._base_url = base_url
        self._api_key = api_key
        self._api_model = api_model
        self._query_instruction = query_instruction
        self._request_timeout_seconds = request_timeout_seconds
        self._transport = transport

    @property
    def spec(self) -> EmbeddingSpec:
        return self._spec

    async def embed(
        self,
        texts: Sequence[str],
        *,
        purpose: EmbeddingPurpose = EmbeddingPurpose.DOCUMENT,
    ) -> Sequence[Sequence[object]]:
        inputs = list(texts)
        if purpose is EmbeddingPurpose.QUERY and self._query_instruction is not None:
            inputs = [self._query_instruction.render(text) for text in inputs]

        payload = {
            "model": self._api_model or self._spec.model,
            "input": inputs,
            "dimensions": self._spec.dimensions,
        }
        headers: dict[str, str] = {}
        if self._api_key is not None:
            headers["Authorization"] = f"Bearer {self._api_key.get_secret_value()}"

        url = f"{self._base_url.rstrip('/')}/embeddings"
        try:
            async with httpx.AsyncClient(
                timeout=self._request_timeout_seconds,
                transport=self._transport,
            ) as client:
                response = await client.post(url, json=payload, headers=headers)
        except httpx.TimeoutException as exc:
            raise EmbeddingTimeoutError("embedding request timed out") from exc
        except httpx.TransportError as exc:
            raise EmbeddingUnavailableError("embedding provider is unavailable") from exc

        self._raise_for_status(response)
        return self._parse_response(response)

    @staticmethod
    def _raise_for_status(response: httpx.Response) -> None:
        status = response.status_code
        if status == 429:
            raise EmbeddingRateLimitError(
                "embedding provider rate limited the request",
                retry_after_seconds=_parse_retry_after(response.headers.get("Retry-After")),
            )
        if status == 408 or status >= 500:
            raise EmbeddingUnavailableError(f"embedding provider returned HTTP {status}")
        if 400 <= status < 500:
            raise EmbeddingProviderRejectedError(
                f"embedding provider rejected the request with HTTP {status}"
            )
        if not 200 <= status < 300:
            raise EmbeddingInvalidResponseError(
                f"embedding provider returned unexpected HTTP {status}"
            )

    @staticmethod
    def _parse_response(response: httpx.Response) -> list[list[object]]:
        try:
            body: Any = response.json()
        except ValueError as exc:
            raise EmbeddingInvalidResponseError("embedding response is not valid JSON") from exc
        if not isinstance(body, dict):
            raise EmbeddingInvalidResponseError("embedding response is not an object")
        data = body.get("data")
        if not isinstance(data, list):
            raise EmbeddingInvalidResponseError("embedding response has no data list")

        by_index: dict[int, list[object]] = {}
        for item in data:
            if not isinstance(item, dict):
                raise EmbeddingInvalidResponseError("embedding response item is not an object")
            index = _reject_index(item.get("index"))
            embedding = item.get("embedding")
            if not isinstance(embedding, list):
                raise EmbeddingInvalidResponseError("embedding response item has no embedding list")
            by_index[index] = embedding

        expected = set(range(len(data)))
        if set(by_index) != expected or len(by_index) != len(data):
            raise EmbeddingInvalidResponseError("embedding response indices are not exactly 0..n-1")
        return [by_index[index] for index in range(len(data))]
