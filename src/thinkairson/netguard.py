"""Offline enforcement for code ThinkAirson calls.

A Python audit hook sees socket use below any HTTP library. While `offline_guard` is active on
a thread, connections and DNS lookups that are not loopback are refused.

This catches mistakes and mislabelled providers. It is not a sandbox: threads or processes the
provider starts itself, and native code that bypasses Python's socket module, are not covered.
"""

from __future__ import annotations

import ipaddress
import sys
import threading
from collections.abc import Iterator
from contextlib import contextmanager

from .exceptions import OfflineViolationError

_active = threading.local()
_install_lock = threading.Lock()
_installed = False

_ADDRESS_EVENTS = {"socket.connect", "socket.sendto", "socket.sendmsg"}
_HOST_EVENTS = {"socket.getaddrinfo", "socket.gethostbyname"}


def is_loopback(host: str) -> bool:
    if host.lower().rstrip(".") == "localhost":
        return True
    try:
        return ipaddress.ip_address(host.strip("[]").split("%")[0]).is_loopback
    except ValueError:
        return False


def _hook(event: str, args: tuple[object, ...]) -> None:
    if not event.startswith("socket.") or not getattr(_active, "depth", 0):
        return
    if event in _ADDRESS_EVENTS:
        address = args[1] if len(args) > 1 else None
        if not isinstance(address, tuple) or not address:
            return  # Unix domain socket, or an already connected socket
        host = address[0]
    elif event in _HOST_EVENTS:
        host = args[0]
        if host is None:
            return
    else:
        return
    text = host.decode("ascii", "replace") if isinstance(host, bytes) else str(host)
    if not is_loopback(text):
        raise OfflineViolationError("A network connection was blocked: mode is offline")


@contextmanager
def offline_guard(enabled: bool) -> Iterator[None]:
    """Block non-loopback sockets on this thread while the block runs."""
    if not enabled:
        yield
        return
    global _installed
    with _install_lock:
        if not _installed:
            sys.addaudithook(_hook)  # cannot be removed, but does nothing when inactive
            _installed = True
    _active.depth = getattr(_active, "depth", 0) + 1
    try:
        yield
    finally:
        _active.depth -= 1
