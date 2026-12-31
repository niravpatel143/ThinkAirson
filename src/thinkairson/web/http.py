"""HTTP for the web stage.

`SafeFetcher` is for untrusted URLs: from search results, redirects or end users. It connects
only to public addresses, and to exactly the address it checked, so DNS cannot be changed
between the check and the connection. `trusted_get` is for a service the operator configured.
"""

from __future__ import annotations

import http.client
import ipaddress
import re
import socket
import ssl
import threading
import time
import zlib
from collections import OrderedDict
from collections.abc import Callable
from functools import lru_cache
from typing import Generic, NamedTuple, TypeVar
from urllib.parse import SplitResult, quote, urljoin, urlsplit, urlunsplit
from urllib.robotparser import RobotFileParser

import certifi

from ..exceptions import RetrievalError

USER_AGENT = "ThinkAirson/0.3"
ALLOWED_PORTS = frozenset({80, 443})
MAX_REDIRECTS = 5
MAX_URL_CHARS = 2_000
_ROBOTS_BYTES = 500_000
_FORBIDDEN = re.compile(r"[\x00-\x20\x7f\\]")
_NAT64 = ipaddress.ip_network("64:ff9b::/96")

V = TypeVar("V")
StopCheck = Callable[[], bool]


class Response(NamedTuple):
    url: str
    status: int
    headers: dict[str, str]
    body: bytes

    @property
    def content_type(self) -> str:
        return self.headers.get("content-type", "").split(";")[0].strip().lower()


class TTLCache(Generic[V]):
    """Small, thread-safe, in-memory. A lifetime of 0 disables it."""

    def __init__(self, seconds: float, max_items: int = 256) -> None:
        self._seconds = seconds
        self._max = max_items
        self._items: OrderedDict[object, tuple[float, V]] = OrderedDict()
        self._lock = threading.Lock()

    def get(self, key: object) -> V | None:
        with self._lock:
            entry = self._items.get(key)
            if entry is None or time.monotonic() - entry[0] >= self._seconds:
                self._items.pop(key, None)
                return None
            return entry[1]

    def put(self, key: object, value: V) -> None:
        if self._seconds <= 0:
            return
        with self._lock:
            self._items[key] = (time.monotonic(), value)
            self._items.move_to_end(key)
            while len(self._items) > self._max:
                self._items.popitem(last=False)


def is_public_address(address: str) -> bool:
    """True only for ordinary internet addresses."""
    try:
        ip = ipaddress.ip_address(address.split("%")[0])
    except ValueError:
        return False
    if isinstance(ip, ipaddress.IPv6Address):
        if ip.ipv4_mapped is not None:
            return is_public_address(str(ip.ipv4_mapped))
        if ip in _NAT64:
            return is_public_address(str(ipaddress.IPv4Address(int(ip) & 0xFFFFFFFF)))
        if ip.sixtofour is not None or ip.teredo is not None or ip.is_site_local:
            return False
    return ip.is_global and not (ip.is_multicast or ip.is_reserved or ip.is_unspecified)


def parse_url(url: str) -> SplitResult:
    """Validate an untrusted URL and return it normalised, without its fragment."""
    url = url.strip()
    if not url or len(url) > MAX_URL_CHARS or _FORBIDDEN.search(url):
        raise RetrievalError("Invalid URL")
    try:
        parts = urlsplit(url)
        port = parts.port
        host = (parts.hostname or "").rstrip(".").encode("idna").decode("ascii")
    except (ValueError, UnicodeError):
        raise RetrievalError("Invalid URL") from None
    if parts.scheme not in ("http", "https"):
        raise RetrievalError("Only http and https URLs can be read")
    if not host:
        raise RetrievalError("Invalid URL")
    if "@" in parts.netloc:
        raise RetrievalError("URLs containing credentials are not allowed")
    if port is not None and port not in ALLOWED_PORTS:
        raise RetrievalError(f"Port {port} is not allowed")
    netloc = f"[{host}]" if ":" in host else host
    if port is not None and port != (443 if parts.scheme == "https" else 80):
        netloc += f":{port}"
    path = quote(parts.path or "/", safe="/%:@!$&'()*+,;=~-._")
    query = quote(parts.query, safe="/%:@!$&'()*+,;=~-._?")
    return SplitResult(parts.scheme, netloc, path, query, "")


def resolve_public(host: str, port: int) -> str:
    """Resolve a host, refusing it if ANY of its addresses is not public."""
    try:
        found = socket.getaddrinfo(host, port, type=socket.SOCK_STREAM)
    except (OSError, UnicodeError):
        raise RetrievalError(f"Cannot find host {host}") from None
    addresses = [str(item[4][0]) for item in found]
    if not addresses or not all(is_public_address(address) for address in addresses):
        raise RetrievalError(f"{host} is not a public internet address")
    # Prefer IPv4: many PCs have IPv6 addresses but no working IPv6 route.
    return min(addresses, key=lambda address: ":" in address)


@lru_cache(maxsize=1)
def _tls_context() -> ssl.SSLContext:
    """System roots plus certifi's. Python on Windows sees only the roots Windows has cached."""
    context = ssl.create_default_context()
    context.load_verify_locations(cafile=certifi.where())
    return context


class _PinnedHTTPS(http.client.HTTPSConnection):
    """Connects to a chosen address while verifying the certificate for the real host name."""

    def __init__(self, address: str, port: int, host: str, timeout: float) -> None:
        self._context_ = _tls_context()
        super().__init__(address, port, timeout=timeout, context=self._context_)
        self._server_name = host

    def connect(self) -> None:
        raw = socket.create_connection((self.host, self.port), self.timeout)
        try:
            self.sock = self._context_.wrap_socket(raw, server_hostname=self._server_name)
        except BaseException:
            raw.close()
            raise


def _exchange(
    parts: SplitResult,
    address: str,
    *,
    deadline: float,
    max_bytes: int,
    accept: str,
    should_stop: StopCheck,
) -> Response:
    """One request to one address. No proxies, no redirects, bounded time and size."""
    host = parts.hostname or ""
    port = parts.port or (443 if parts.scheme == "https" else 80)
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise RetrievalError("Timed out")
    connection: http.client.HTTPConnection = (
        _PinnedHTTPS(address, port, host, remaining)
        if parts.scheme == "https"
        else http.client.HTTPConnection(address, port, timeout=remaining)
    )
    response: http.client.HTTPResponse | None = None
    try:
        connection.request(
            "GET",
            urlunsplit(("", "", parts.path or "/", parts.query, "")),
            headers={
                "Host": parts.netloc,
                "User-Agent": USER_AGENT,
                "Accept": accept,
                "Accept-Encoding": "identity",
            },
        )
        response = connection.getresponse()
        headers = {key.lower(): value for key, value in response.getheaders()}
        body = b""
        if response.status == 200:
            body = _read(response, headers, max_bytes, deadline, should_stop)
        return Response(urlunsplit(parts), response.status, headers, body)
    except ssl.SSLCertVerificationError:
        raise RetrievalError(f"{host} has an invalid certificate") from None
    except TimeoutError:
        raise RetrievalError(f"{host} timed out", retryable=True) from None
    except (OSError, http.client.HTTPException, ValueError, zlib.error) as exc:
        raise RetrievalError(
            f"Connection to {host} failed ({type(exc).__name__})", retryable=True
        ) from None
    finally:
        if response is not None:
            response.close()
        connection.close()


def _read(
    response: http.client.HTTPResponse,
    headers: dict[str, str],
    max_bytes: int,
    deadline: float,
    should_stop: StopCheck,
) -> bytes:
    encoding = headers.get("content-encoding", "identity").strip().lower()
    if encoding not in ("identity", "", "gzip", "x-gzip"):
        raise RetrievalError(f"Unsupported content encoding {encoding[:20]!r}")
    unpack = zlib.decompressobj(31) if "gzip" in encoding else None
    pieces = bytearray()
    while chunk := response.read1(65_536):
        if should_stop():
            raise RetrievalError("Abandoned")
        if time.monotonic() >= deadline:
            raise RetrievalError("Timed out")
        # The output cap defeats compression bombs.
        pieces += unpack.decompress(chunk, max_bytes + 1) if unpack else chunk
        if len(pieces) > max_bytes:
            raise RetrievalError(f"Page is larger than {max_bytes} bytes")
    return bytes(pieces)


def trusted_get(
    url: str, *, timeout: float, max_bytes: int, should_stop: StopCheck = lambda: False
) -> Response:
    """GET from an operator-configured service, which may be on a private address."""
    parts = urlsplit(url)
    return _exchange(
        parts,
        parts.hostname or "",
        deadline=time.monotonic() + timeout,
        max_bytes=max_bytes,
        accept="application/json",
        should_stop=should_stop,
    )


class SafeFetcher:
    def __init__(
        self, *, timeout: float, max_bytes: int, cache_seconds: float, respect_robots: bool
    ) -> None:
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._respect_robots = respect_robots
        self._pages: TTLCache[Response] = TTLCache(cache_seconds, max_items=64)
        self._robots: TTLCache[RobotFileParser] = TTLCache(max(cache_seconds, 60))

    def get(
        self, url: str, *, check_robots: bool = True, should_stop: StopCheck = lambda: False
    ) -> Response:
        """Fetch a page or raise RetrievalError. Every redirect is checked like a new URL."""
        parts = parse_url(url)
        key = (urlunsplit(parts), check_robots and self._respect_robots)
        if cached := self._pages.get(key):
            return cached
        deadline = time.monotonic() + self._timeout
        response = self._follow(
            parts,
            deadline,
            self._max_bytes,
            should_stop,
            robots=check_robots and self._respect_robots,
        )
        if response.status != 200:
            hint = {
                401: " (sign-in required)",
                403: " (access refused)",
                404: " (not found)",
                429: " (too many requests)",
            }.get(response.status, "")
            raise RetrievalError(f"{parts.hostname} returned HTTP {response.status}{hint}")
        self._pages.put(key, response)
        return response

    def _follow(
        self,
        parts: SplitResult,
        deadline: float,
        max_bytes: int,
        should_stop: StopCheck,
        *,
        robots: bool,
    ) -> Response:
        for _ in range(MAX_REDIRECTS + 1):
            host = parts.hostname or ""
            port = parts.port or (443 if parts.scheme == "https" else 80)
            address = resolve_public(host, port)
            if robots and not self._allowed(parts, deadline, should_stop):
                raise RetrievalError(f"{host} asks automated readers not to open this page")
            response = _exchange(
                parts,
                address,
                deadline=deadline,
                max_bytes=max_bytes,
                accept="text/html,application/xhtml+xml,application/pdf,text/plain;q=0.9",
                should_stop=should_stop,
            )
            location = response.headers.get("location")
            if response.status not in (301, 302, 303, 307, 308) or not location:
                return response
            try:
                target = parse_url(urljoin(response.url, location))
            except ValueError:
                raise RetrievalError(f"{host} sent an invalid redirect") from None
            if parts.scheme == "https" and target.scheme == "http":
                raise RetrievalError(f"{host} redirected to an insecure address")
            parts = target
        raise RetrievalError("Too many redirects")

    def _allowed(self, parts: SplitResult, deadline: float, should_stop: StopCheck) -> bool:
        origin = f"{parts.scheme}://{parts.netloc}"
        rules = self._robots.get(origin)
        if rules is None:
            rules = RobotFileParser()
            target = SplitResult(parts.scheme, parts.netloc, "/robots.txt", "", "")
            try:
                response = self._follow(target, deadline, _ROBOTS_BYTES, should_stop, robots=False)
            except RetrievalError as exc:
                raise RetrievalError(f"Cannot read robots.txt: {exc}") from None
            # RFC 9309: a missing file allows everything, a server error allows nothing.
            if response.status == 200:
                rules.parse(response.body.decode("utf-8", "replace").splitlines())
            elif response.status >= 500 or response.status == 429:
                rules.parse(["User-agent: *", "Disallow: /"])
            else:
                rules.parse([])
            self._robots.put(origin, rules)
        return rules.can_fetch(USER_AGENT, urlunsplit(parts))
