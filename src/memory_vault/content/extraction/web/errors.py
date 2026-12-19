"""Machine-readable error codes for web-page source retrieval.

Each constant's value equals its name. Codes are grouped by the slice that
introduces the corresponding check; transport, HTTP and parsing codes are
added by the modules that raise them so every defined code has a producer.

This module must stay free of ``httpx``, ``httpcore`` and ``lxml`` imports.
"""

from typing import Final

# URL validation codes
WEB_URL_INVALID: Final[str] = "WEB_URL_INVALID"
WEB_URL_TOO_LONG: Final[str] = "WEB_URL_TOO_LONG"
WEB_UNSUPPORTED_SCHEME: Final[str] = "WEB_UNSUPPORTED_SCHEME"
WEB_USERINFO_NOT_ALLOWED: Final[str] = "WEB_USERINFO_NOT_ALLOWED"
WEB_PORT_NOT_ALLOWED: Final[str] = "WEB_PORT_NOT_ALLOWED"
WEB_HOST_INVALID: Final[str] = "WEB_HOST_INVALID"
WEB_HOST_BLOCKED: Final[str] = "WEB_HOST_BLOCKED"
WEB_BLOCKED_ADDRESS: Final[str] = "WEB_BLOCKED_ADDRESS"

# DNS resolution codes
WEB_DNS_NOT_FOUND: Final[str] = "WEB_DNS_NOT_FOUND"
WEB_DNS_TEMPORARY: Final[str] = "WEB_DNS_TEMPORARY"
WEB_DNS_TIMEOUT: Final[str] = "WEB_DNS_TIMEOUT"
WEB_DNS_FAILURE: Final[str] = "WEB_DNS_FAILURE"

# Transport and timeout codes
WEB_CONNECT_TIMEOUT: Final[str] = "WEB_CONNECT_TIMEOUT"
WEB_READ_TIMEOUT: Final[str] = "WEB_READ_TIMEOUT"
WEB_WRITE_TIMEOUT: Final[str] = "WEB_WRITE_TIMEOUT"
WEB_POOL_TIMEOUT: Final[str] = "WEB_POOL_TIMEOUT"
WEB_TOTAL_TIMEOUT: Final[str] = "WEB_TOTAL_TIMEOUT"
WEB_PARSE_TIMEOUT: Final[str] = "WEB_PARSE_TIMEOUT"
WEB_CONNECT_ERROR: Final[str] = "WEB_CONNECT_ERROR"
WEB_TLS_ERROR: Final[str] = "WEB_TLS_ERROR"
WEB_PROTOCOL_ERROR: Final[str] = "WEB_PROTOCOL_ERROR"
WEB_HTTP_ERROR: Final[str] = "WEB_HTTP_ERROR"
WEB_REQUEST_INVALID: Final[str] = "WEB_REQUEST_INVALID"
WEB_PROXY_ERROR: Final[str] = "WEB_PROXY_ERROR"

# HTTP status and redirect codes
WEB_HTTP_CLIENT_ERROR: Final[str] = "WEB_HTTP_CLIENT_ERROR"
WEB_HTTP_SERVER_ERROR: Final[str] = "WEB_HTTP_SERVER_ERROR"
WEB_HTTP_REQUEST_TIMEOUT: Final[str] = "WEB_HTTP_REQUEST_TIMEOUT"
WEB_HTTP_RATE_LIMITED: Final[str] = "WEB_HTTP_RATE_LIMITED"
WEB_HTTP_STATUS: Final[str] = "WEB_HTTP_STATUS"
WEB_REDIRECT_INVALID: Final[str] = "WEB_REDIRECT_INVALID"
WEB_REDIRECT_LOOP: Final[str] = "WEB_REDIRECT_LOOP"
WEB_REDIRECT_INSECURE: Final[str] = "WEB_REDIRECT_INSECURE"
WEB_TOO_MANY_REDIRECTS: Final[str] = "WEB_TOO_MANY_REDIRECTS"

# Response size and body codes
WEB_RESPONSE_TOO_LARGE: Final[str] = "WEB_RESPONSE_TOO_LARGE"
WEB_HEADERS_TOO_LARGE: Final[str] = "WEB_HEADERS_TOO_LARGE"
WEB_UNSUPPORTED_CONTENT_TYPE: Final[str] = "WEB_UNSUPPORTED_CONTENT_TYPE"
WEB_DECODING_ERROR: Final[str] = "WEB_DECODING_ERROR"

# HTML parsing codes
WEB_PARSE_FAILED: Final[str] = "WEB_PARSE_FAILED"
WEB_MEMORY: Final[str] = "WEB_MEMORY"
NO_TEXT_LAYER: Final[str] = "NO_TEXT_LAYER"
