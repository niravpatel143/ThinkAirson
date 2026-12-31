"""Exception hierarchy. Everything ThinkAirson raises on purpose derives from ThinkAirsonError."""

from __future__ import annotations


class ThinkAirsonError(Exception):
    """Base class for all ThinkAirson errors."""


class ConfigurationError(ThinkAirsonError):
    """Invalid configuration, or a request the configured mode does not permit."""


class InputError(ThinkAirsonError, ValueError):
    """A caller-supplied argument is invalid."""


class DocumentProcessingError(ThinkAirsonError):
    """A document could not be read, decoded or accepted."""


class ResearchError(ThinkAirsonError):
    """A research run finished without a usable result."""


class WorkflowError(ThinkAirsonError):
    """A plan is invalid or a workflow stage broke unexpectedly."""


class CancellationError(ThinkAirsonError):
    """The run was cancelled by the caller."""


class ThinkAirsonTimeoutError(ThinkAirsonError, TimeoutError):
    """A time limit was exceeded. Also catchable as the built-in TimeoutError."""


class RetrievalError(ThinkAirsonError):
    """A search or web page request failed. Only ``retryable`` failures are retried."""

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class StorageError(ThinkAirsonError):
    """The research history database could not be opened, read or written."""


class OfflineViolationError(ThinkAirsonError):
    """Code running in offline mode tried to use the network."""


class ProviderError(ThinkAirsonError):
    """A model provider failed.

    Set ``retryable=True`` for transient failures; only those are retried.
    """

    def __init__(self, message: str, *, retryable: bool = False) -> None:
        super().__init__(message)
        self.retryable = retryable


class ProviderTimeoutError(ProviderError, ThinkAirsonTimeoutError):
    """A single provider call exceeded its time limit."""


class InvalidOutputError(ProviderError):
    """A provider answered, but not with output matching the requested schema."""
