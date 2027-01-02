import json

import httpx
import pytest
from pydantic import SecretStr

from memory_vault.content.embeddings import (
    EmbeddingInvalidResponseError,
    EmbeddingProviderRejectedError,
    EmbeddingPurpose,
    EmbeddingRateLimitError,
    EmbeddingSpec,
    EmbeddingTimeoutError,
    EmbeddingUnavailableError,
    QueryInstruction,
)
from memory_vault.content.embeddings.openai_compatible import (
    OpenAICompatibleEmbeddingProvider,
)

SPEC = EmbeddingSpec(provider="openai_compatible", model="base-model", dimensions=3)
INSTRUCTION = QueryInstruction(slug="test", text="retrieve")


def _provider(
    handler,
    *,
    api_key: str | None = None,
    api_model: str | None = None,
    query_instruction: QueryInstruction | None = None,
) -> OpenAICompatibleEmbeddingProvider:
    return OpenAICompatibleEmbeddingProvider(
        SPEC,
        base_url="http://example.test/v1/",
        api_key=SecretStr(api_key) if api_key is not None else None,
        api_model=api_model,
        query_instruction=query_instruction,
        transport=httpx.MockTransport(handler),
    )


def _json_response(body: object, status: int = 200) -> httpx.Response:
    return httpx.Response(status, content=json.dumps(body).encode())


async def test_request_shape_headers_and_document_input() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response(
            {
                "data": [
                    {"index": 1, "embedding": [3.0, 4.0, 5.0]},
                    {"index": 0, "embedding": [1.0, 2.0, 3.0]},
                ]
            }
        )

    provider = _provider(
        handler, api_key="key", api_model="routed-model", query_instruction=INSTRUCTION
    )
    result = await provider.embed(["alpha", "beta"], purpose=EmbeddingPurpose.DOCUMENT)

    assert [list(vector) for vector in result] == [[1.0, 2.0, 3.0], [3.0, 4.0, 5.0]]
    request = seen[0]
    assert str(request.url) == "http://example.test/v1/embeddings"
    assert request.headers["authorization"] == "Bearer key"
    assert json.loads(request.content) == {
        "model": "routed-model",
        "input": ["alpha", "beta"],
        "dimensions": 3,
    }


async def test_no_authorization_header_without_key_and_model_defaults_to_base() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    provider = _provider(handler, api_key=None)
    await provider.embed(["alpha"])

    assert "authorization" not in seen[0].headers
    assert json.loads(seen[0].content)["model"] == "base-model"


async def test_query_instruction_prefixes_only_query_requests() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    provider = _provider(handler, query_instruction=INSTRUCTION)
    await provider.embed(["doc"], purpose=EmbeddingPurpose.DOCUMENT)
    await provider.embed(["q"], purpose=EmbeddingPurpose.QUERY)

    assert json.loads(seen[0].content)["input"] == ["doc"]
    assert json.loads(seen[1].content)["input"] == ["Instruct: retrieve\nQuery:q"]


async def test_query_purpose_without_instruction_sends_raw_text() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _json_response({"data": [{"index": 0, "embedding": [1.0, 2.0, 3.0]}]})

    provider = _provider(handler, query_instruction=None)
    await provider.embed(["q"], purpose=EmbeddingPurpose.QUERY)
    assert json.loads(seen[0].content)["input"] == ["q"]


async def test_timeout_maps_to_embedding_timeout_error() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ReadTimeout("slow", request=request)

    provider = _provider(handler)
    with pytest.raises(EmbeddingTimeoutError) as exc_info:
        await provider.embed(["text"])
    assert exc_info.value.code == "EMBEDDING_TIMEOUT"


async def test_transport_error_maps_to_unavailable() -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("refused", request=request)

    provider = _provider(handler)
    with pytest.raises(EmbeddingUnavailableError) as exc_info:
        await provider.embed(["text"])
    assert exc_info.value.code == "EMBEDDING_PROVIDER_UNAVAILABLE"


@pytest.mark.parametrize(
    ("header", "expected"),
    [
        ("7", 7.0),
        ("0.5", 0.5),
        ("0", None),
        ("-3", None),
        ("bad", None),
        ("Wed, 21 Oct 2015 07:28:00 GMT", None),
    ],
)
async def test_rate_limit_retry_after_parsing(header: str, expected: float | None) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(429, headers={"Retry-After": header}, content=b"secret body")

    provider = _provider(handler)
    with pytest.raises(EmbeddingRateLimitError) as exc_info:
        await provider.embed(["text"])
    assert exc_info.value.code == "EMBEDDING_RATE_LIMITED"
    assert exc_info.value.retry_after_seconds == expected
    assert "secret body" not in str(exc_info.value)


@pytest.mark.parametrize("status", [408, 500, 503])
async def test_retryable_http_statuses_map_to_unavailable(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=b"secret body")

    provider = _provider(handler)
    with pytest.raises(EmbeddingUnavailableError) as exc_info:
        await provider.embed(["text"])
    assert str(status) in (exc_info.value.message or "")
    assert "secret body" not in str(exc_info.value)


@pytest.mark.parametrize("status", [400, 422, 401])
async def test_client_errors_map_to_provider_rejected(status: int) -> None:
    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(status, content=b"unsupported dimensions")

    provider = _provider(handler)
    with pytest.raises(EmbeddingProviderRejectedError) as exc_info:
        await provider.embed(["text"])
    assert exc_info.value.code == "EMBEDDING_PROVIDER_REJECTED"
    assert str(status) in (exc_info.value.message or "")
    assert "unsupported dimensions" not in str(exc_info.value)


async def test_unexpected_status_and_malformed_json_are_invalid_responses() -> None:
    provider = _provider(lambda request: httpx.Response(302, headers={"Location": "x"}))
    with pytest.raises(EmbeddingInvalidResponseError):
        await provider.embed(["text"])

    provider = _provider(lambda request: httpx.Response(200, content=b"not-json"))
    with pytest.raises(EmbeddingInvalidResponseError):
        await provider.embed(["text"])


@pytest.mark.parametrize(
    "body",
    [
        {"data": "not-a-list"},
        {"data": ["not-an-object"]},
        {"data": [{"index": True, "embedding": [1.0]}]},
        {"data": [{"index": "0", "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": "not-a-list"}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 2, "embedding": [1.0]}]},
        {"data": [{"index": 0, "embedding": [1.0]}, {"index": 0, "embedding": [1.0]}]},
    ],
)
async def test_malformed_response_schema_is_invalid_response(body: object) -> None:
    provider = _provider(lambda request: _json_response(body))
    with pytest.raises(EmbeddingInvalidResponseError):
        await provider.embed(["text"])


async def test_error_messages_never_contain_input_text_or_key() -> None:
    secret_text = "secret-input-text"
    secret_key = "secret-api-key"

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(400, content=b"body")

    provider = _provider(handler, api_key=secret_key)
    with pytest.raises(EmbeddingProviderRejectedError) as exc_info:
        await provider.embed([secret_text])
    message = str(exc_info.value)
    assert secret_text not in message
    assert secret_key not in message
