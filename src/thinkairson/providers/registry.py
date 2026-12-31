"""Provider registration and offline-mode gating, for models and search alike."""

from __future__ import annotations

import threading
from typing import Generic, Protocol, TypeVar

from ..config import ExecutionMode
from ..exceptions import ConfigurationError
from .base import ProviderLocality


class _Provider(Protocol):
    @property
    def name(self) -> str: ...

    @property
    def locality(self) -> ProviderLocality: ...


P = TypeVar("P", bound=_Provider)


class ProviderRegistry(Generic[P]):
    def __init__(self, mode: ExecutionMode, kind: type[P]) -> None:
        self._mode = mode
        self._kind = kind
        self._providers: dict[str, P] = {}
        self._lock = threading.Lock()

    def register(self, provider: P, *, replace: bool = False) -> None:
        name = getattr(provider, "name", None)
        if not isinstance(provider, self._kind) or not isinstance(name, str) or not name:
            raise ConfigurationError(
                f"A provider must subclass {self._kind.__name__} and set `name`"
            )
        if not isinstance(getattr(provider, "locality", None), ProviderLocality):
            raise ConfigurationError(f"Provider {name!r} must declare a ProviderLocality")
        with self._lock:
            if name in self._providers and not replace:
                raise ConfigurationError(f"Provider {name!r} is already registered")
            self._providers[name] = provider

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._providers)

    def get(self, name: str) -> P:
        """Return a provider this mode permits. There is no fallback to another provider."""
        with self._lock:
            provider = self._providers.get(name)
        if provider is None:
            raise ConfigurationError(
                f"Provider {name!r} is not registered (registered: {self.names() or 'none'})"
            )
        if self._mode is ExecutionMode.OFFLINE and provider.locality is not ProviderLocality.LOCAL:
            raise ConfigurationError(f"Provider {name!r} uses the network; mode is offline")
        return provider
