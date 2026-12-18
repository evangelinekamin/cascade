"""A provider error that cannot succeed on retry must be told apart from one that can.

The verify loop spends its retry and escalation budget on any exception a worker
iteration raises. That is right for a timeout or a 502, and wrong for a session
limit, a dead key or an unknown model: retrying those costs the user time and
money and buries the real cause. These tests pin the split over a table of real
upstream message strings.
"""

import pytest

from cascade.providers._acp_transport import AcpError, AcpTurnCeilingError
from cascade.providers.errors import (
    ProviderErrorKind,
    classify_provider_error,
    is_fatal_provider_error,
    is_terminal_provider_error,
)

FATAL_MESSAGES = [
    # session / usage limits -- the failure the user actually hit
    "You've hit your session limit - resets 12:50am",
    "Claude AI usage limit reached|1837036800",
    "You have exceeded your usage limit for this billing period",
    # auth
    "401 Unauthorized",
    "Error code: 401 - {'error': {'message': 'Incorrect API key provided: sk-***'}}",
    "invalid api key",
    "No API key provided",
    "AuthenticationError: invalid x-api-key",
    "403 Forbidden: your account does not have access to this model",
    "permission denied while accessing the model",
    # billing
    "402 Payment Required",
    "insufficient credits: add more credits at openrouter.ai/credits",
    "You exceeded your current quota, please check your plan and billing details",
    "insufficient_quota",
    # unknown model
    "404 model not found: openai/gpt-5.6-lunar",
    "The model `kimi-k4` does not exist or you do not have access to it",
    "unknown model: claude-fable-9",
    # context length
    "This model's maximum context length is 200000 tokens, however you requested 240112",
    "context_length_exceeded",
    "prompt is too long: 250000 tokens > 200000 maximum",
]

TRANSIENT_MESSAGES = [
    "upstream 502 Bad Gateway",
    "503 Service Unavailable",
    "500 Internal Server Error",
    "504 Gateway Timeout",
    "Request timed out",
    "Read timeout on endpoint",
    "Connection reset by peer",
    "stream ended before the response was complete",
    "truncated stream: no stop reason received",
    "429 Too Many Requests: rate limit exceeded, please retry",
    "429 Rate limit reached for requests",
    "Rate limit reached for tokens per minute",
    "Overloaded",
    "boom",
]


@pytest.mark.parametrize("message", FATAL_MESSAGES)
def test_fatal_upstream_messages_are_fatal(message):
    assert classify_provider_error(RuntimeError(message)) is ProviderErrorKind.FATAL
    assert is_fatal_provider_error(RuntimeError(message)) is True


@pytest.mark.parametrize("message", TRANSIENT_MESSAGES)
def test_transient_upstream_messages_are_transient(message):
    assert classify_provider_error(RuntimeError(message)) is ProviderErrorKind.TRANSIENT
    assert is_fatal_provider_error(RuntimeError(message)) is False


def test_a_session_limit_wins_over_a_rate_limit_status():
    """Anthropic returns the session limit as a 429; the phrase is the truth."""
    exc = RuntimeError("429 Too Many Requests: You've hit your session limit")
    assert classify_provider_error(exc) is ProviderErrorKind.FATAL


def test_timeout_and_connection_types_are_transient_whatever_they_say():
    assert classify_provider_error(TimeoutError("404")) is ProviderErrorKind.TRANSIENT
    assert classify_provider_error(ConnectionError("nope")) is ProviderErrorKind.TRANSIENT


def test_sdk_exception_types_are_fatal_by_class_name():
    """Provider SDKs raise typed errors whose message may carry no status text."""

    class AuthenticationError(Exception):
        pass

    class PermissionDeniedError(Exception):
        pass

    class NotFoundError(Exception):
        pass

    for cls in (AuthenticationError, PermissionDeniedError, NotFoundError):
        assert classify_provider_error(cls("")) is ProviderErrorKind.FATAL


def test_status_code_attributes_are_read_when_the_message_is_bare():
    class ApiError(Exception):
        def __init__(self, status_code):
            super().__init__("request failed")
            self.status_code = status_code

    assert classify_provider_error(ApiError(402)) is ProviderErrorKind.FATAL
    assert classify_provider_error(ApiError(503)) is ProviderErrorKind.TRANSIENT


CEILING_MESSAGE = (
    "ACP session/prompt ran past its 30-second ceiling; the agent was stopped"
)
INACTIVITY_MESSAGE = (
    "ACP session/prompt timed out: no activity from the agent for 30 seconds; "
    "the agent was stopped"
)


def test_an_exhausted_turn_ceiling_is_fatal_and_terminal():
    """The turn spent its whole budget while actively working: no retry could differ."""
    exc = AcpTurnCeilingError(CEILING_MESSAGE)
    assert classify_provider_error(exc) is ProviderErrorKind.FATAL
    assert is_fatal_provider_error(exc) is True
    assert is_terminal_provider_error(exc) is True


def test_an_ordinary_acp_inactivity_timeout_stays_transient_and_retryable():
    """Silence is weather: the same turn can succeed once the agent answers."""
    exc = AcpError(INACTIVITY_MESSAGE)
    assert classify_provider_error(exc) is ProviderErrorKind.TRANSIENT
    assert is_fatal_provider_error(exc) is False
    assert is_terminal_provider_error(exc) is False


def test_only_the_ceiling_is_terminal_so_other_fatal_errors_may_still_fall_back():
    exc = RuntimeError("You've hit your session limit - resets 12:50am")
    assert is_fatal_provider_error(exc) is True
    assert is_terminal_provider_error(exc) is False
