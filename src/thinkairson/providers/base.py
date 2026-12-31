"""The contract a model provider implements."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable
from enum import StrEnum
from typing import Any, ClassVar

from pydantic import BaseModel, ConfigDict, Field


class ProviderLocality(StrEnum):
    LOCAL = "local"  # in-process or loopback only
    NETWORK = "network"  # sends data off this machine


class GenerationRequest(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    system: str = Field(repr=False)
    prompt: str = Field(repr=False)
    model: str | None = None
    max_output_tokens: int = 1024
    temperature: float = 0.0
    timeout_seconds: float = 120.0
    json_schema: dict[str, Any] | None = Field(
        default=None, description="If set, the reply must be JSON matching this schema."
    )
    should_stop: Callable[[], bool] | None = Field(
        default=None,
        exclude=True,
        repr=False,
        description="Becomes true when nobody is waiting any more. Poll it while streaming.",
    )


class GenerationResponse(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    text: str = Field(repr=False)
    model: str | None = None


class ProviderHealth(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True)

    available: bool
    detail: str = ""


class LLMProvider(ABC):
    """Subclass this to connect a model.

    ``locality`` has no default on purpose: every provider must declare whether data leaves
    the machine, because offline mode relies on that declaration.
    """

    name: ClassVar[str]
    locality: ProviderLocality

    @abstractmethod
    def generate(self, request: GenerationRequest) -> GenerationResponse:
        """Return a completion or raise ProviderError. Honour ``request.timeout_seconds``."""

    @abstractmethod
    def health(self) -> ProviderHealth:
        """Report whether the provider can currently serve requests."""
