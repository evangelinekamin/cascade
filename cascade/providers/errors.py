"""Telling a provider error that a retry could survive from one that cannot.

Providers reach the swarm through many transports -- SDK clients, raw HTTP, CLI
proxies -- and most of them surface upstream trouble as a plain ``RuntimeError``
carrying the vendor's own text. The verify loop therefore cannot dispatch on
exception type alone, and it must not treat every exception the same way: a
timeout or a 502 is worth a retry on the escalation lane, while a session limit,
a revoked key, an empty balance, an unknown model or an over-long prompt will
fail identically every time. Retrying those spends the user's budget to rediscover
a fact the first response already stated, and buries that statement under a
generic abandonment message.

So this module is deliberately a *pure* classifier over (type, message, status):
no I/O, no provider imports, trivially testable against a table of real upstream
strings.
"""

import re
from enum import Enum

__all__ = [
    "ProviderErrorKind",
    "classify_provider_error",
    "is_fatal_provider_error",
    "is_terminal_provider_error",
]


class ProviderErrorKind(str, Enum):
    """What a retry would be worth."""

    TRANSIENT = "transient"
    FATAL = "fatal"


# Exception classes that are transient whatever their message says. A timeout
# that happens to quote a 404 from the body is still a timeout.
_TRANSIENT_TYPES = (TimeoutError, ConnectionError)

# Error classes named for a condition no retry can clear. Matched by bare class
# name because the SDKs are optional dependencies here, and so this module
# imports no provider. A turn stopped for running a tool outside Cascade's gate
# must not be replayed: the injection that caused it is still in the prompt.
_FATAL_TYPE_NAMES = frozenset({
    "AuthenticationError",
    "PermissionDeniedError",
    "NotFoundError",
    "InsufficientCreditsError",
    "ContextLengthExceededError",
    "AcpSecurityError",
    # Exhausting the absolute turn ceiling spent the turn's whole budget while
    # actively working; no retry on any provider could make it succeed.
    "AcpTurnCeilingError",
})

# Error classes whose turn may not be replayed at all -- not on the provider
# that raised them and not on a different one. Matched by bare class name for
# the same reason as the fatal table above.
_TERMINAL_TYPE_NAMES = frozenset({
    "AcpTurnCeilingError",
})

# HTTP statuses that describe the request itself, not the weather.
_FATAL_STATUSES = frozenset({401, 402, 403, 404})

# Phrases that settle the question before any status code is consulted, because
# vendors deliver several of these over otherwise-retryable statuses (Anthropic
# returns the session limit as a 429).
_FATAL_PHRASES = (
    # session / usage limits
    r"session limit",
    r"usage limit",
    r"limit reached",
    r"hit your limit",
    # authentication
    r"unauthoriz",
    r"invalid[_ ]api[_ ]key",
    r"incorrect api key",
    r"no api key",
    r"missing api key",
    r"invalid x-api-key",
    r"api key not (?:found|configured)",
    # authorization
    r"forbidden",
    r"permission denied",
    r"do(?:es)? not have access",
    r"not authorized",
    # billing
    r"payment required",
    r"insufficient[_ ](?:credits|quota|funds|balance)",
    r"exceeded your current quota",
    r"billing details",
    # unknown model
    r"model not found",
    r"unknown model",
    r"no such model",
    r"invalid model",
    r"does not exist or you do not have access",
    # prompt too large for the model
    r"context[_ ]length[_ ]exceeded",
    r"maximum context length",
    r"context window",
    r"prompt is too long",
)

_FATAL_PHRASE_RE = re.compile("|".join(_FATAL_PHRASES), re.IGNORECASE)

# A bare status code somewhere in the vendor's text, e.g. "Error code: 401 - ...".
_STATUS_RE = re.compile(r"\b([1-5]\d{2})\b")


def _status_of(exc: BaseException) -> "int | None":
    """The HTTP status an SDK error carries, if it exposes one."""
    for attribute in ("status_code", "status", "http_status", "code"):
        value = getattr(exc, attribute, None)
        if isinstance(value, int) and 100 <= value <= 599:
            return value
    return None


def classify_provider_error(exc: BaseException) -> ProviderErrorKind:
    """Say whether retrying *exc* could ever produce a different outcome.

    Fatal wins over transient on message text, because the specific phrase is
    more trustworthy than the status it happens to arrive with. Anything the
    table does not recognise is TRANSIENT: an unknown failure is retried, which
    is the safe direction -- it costs one extra attempt, where a wrong FATAL
    would abandon work that would have succeeded.
    """
    if isinstance(exc, _TRANSIENT_TYPES):
        return ProviderErrorKind.TRANSIENT
    if type(exc).__name__ in _FATAL_TYPE_NAMES:
        return ProviderErrorKind.FATAL

    message = str(exc)
    if _FATAL_PHRASE_RE.search(message):
        return ProviderErrorKind.FATAL

    status = _status_of(exc)
    if status is None:
        found = _STATUS_RE.search(message)
        status = int(found.group(1)) if found else None
    if status in _FATAL_STATUSES:
        return ProviderErrorKind.FATAL
    return ProviderErrorKind.TRANSIENT


def is_fatal_provider_error(exc: BaseException) -> bool:
    """Convenience predicate over :func:`classify_provider_error`."""
    return classify_provider_error(exc) is ProviderErrorKind.FATAL


def is_terminal_provider_error(exc: BaseException) -> bool:
    """Whether *exc* ends the turn with no replay allowed at all.

    A fatal error says this attempt cannot succeed; a terminal error says no
    further attempt at the turn may be made even by a different provider that
    would otherwise be an independent recovery lane. Exhausting the absolute
    turn ceiling is terminal: replaying the turn anywhere -- same lane,
    escalation lane, configured fallback -- replays the exact overrun that
    stopped it. Identified by bare class name, like the fatal table, so this
    module still imports no provider. Every other fatal error remains eligible
    for the configured-provider recovery path.
    """
    return type(exc).__name__ in _TERMINAL_TYPE_NAMES
