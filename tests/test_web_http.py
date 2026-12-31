"""Safe fetching, tested against a loopback server with address checks redirected to it."""

from __future__ import annotations

import gzip
import socket
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import pytest

from thinkairson import RetrievalError
from thinkairson.web import http as web_http
from thinkairson.web.http import SafeFetcher, TTLCache, is_public_address, parse_url, resolve_public


class Site:
    """Serves `pages[path] = (status, headers, body)` for every host name."""

    def __init__(self) -> None:
        self.pages: dict[str, tuple[int, dict[str, str], bytes]] = {}
        self.seen: list[tuple[str, str]] = []
        self.delay = 0.0
        site = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, *args):
                pass

            def do_GET(self):
                host = self.headers["Host"].split(":")[0]
                site.seen.append((host, self.path))
                path = self.path.split("?")[0]
                status, headers, body = site.pages.get(
                    host + path, site.pages.get(path, (404, {}, b""))
                )
                self.send_response(status)
                for key, value in headers.items():
                    self.send_header(key, value)
                self.end_headers()
                try:
                    for start in range(0, len(body), 65_536):
                        self.wfile.write(body[start : start + 65_536])
                        time.sleep(site.delay)
                except OSError:
                    pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.server.server_port
        threading.Thread(
            target=lambda: self.server.serve_forever(poll_interval=0.01), daemon=True
        ).start()

    def html(self, path: str, body: str, status: int = 200, **headers: str) -> None:
        self.pages[path] = (
            status,
            {"Content-Type": "text/html; charset=utf-8", **headers},
            body.encode(),
        )

    def url(self, path: str, host: str = "site.test") -> str:
        return f"http://{host}:{self.port}{path}"


@pytest.fixture
def site(monkeypatch):
    server = Site()
    monkeypatch.setattr(web_http, "ALLOWED_PORTS", frozenset({80, 443, server.port}))
    monkeypatch.setattr(web_http, "resolve_public", lambda host, port: "127.0.0.1")
    yield server
    server.server.shutdown()
    server.server.server_close()


def fetcher(**options):
    settings = {"timeout": 5, "max_bytes": 100_000, "cache_seconds": 60, "respect_robots": True}
    return SafeFetcher(**{**settings, **options})


@pytest.mark.parametrize(
    "address",
    [
        "127.0.0.1",
        "10.0.0.1",
        "172.16.0.1",
        "192.168.1.1",
        "169.254.169.254",
        "100.64.0.1",
        "0.0.0.0",  # noqa: S104
        "224.0.0.1",
        "255.255.255.255",
        "::1",
        "::",
        "fe80::1%eth0",
        "fc00::1",
        "::ffff:127.0.0.1",
        "::ffff:10.0.0.1",
        "64:ff9b::7f00:1",
        "2002:7f00:1::",
        "ff02::1",
        "nonsense",
    ],
)
def test_private_addresses_are_refused(address):
    assert not is_public_address(address)


@pytest.mark.parametrize("address", ["93.184.216.34", "2606:4700:4700::1111", "64:ff9b::808:808"])
def test_public_addresses_are_allowed(address):
    assert is_public_address(address)


@pytest.mark.parametrize(
    "url",
    [
        "file:///etc/passwd",
        "ftp://example.com/",
        "gopher://example.com/",
        "javascript:alert(1)",
        "http://user:pass@example.com/",
        "http://example.com:22/",
        "http://example.com:notaport/",
        "http://example.com/a\r\nHost: evil",
        "http://example.com\\@127.0.0.1/",
        "http://[::1/",
        "http:///path",
        "//example.com/",
        "",
        "http://example.com/" + "a" * 3000,
    ],
)
def test_bad_urls_are_refused(url):
    with pytest.raises(RetrievalError):
        parse_url(url)


def test_url_normalisation():
    assert parse_url("HTTPS://Example.COM:443/a b?q=ü#x".replace(" ", "%20")).geturl() == (
        "https://example.com/a%20b?q=%C3%BC"
    )
    assert parse_url("http://bücher.example/").hostname == "xn--bcher-kva.example"


def answers(*addresses):
    return lambda *a, **k: [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (x, 80)) for x in addresses]


@pytest.mark.parametrize("found", [["127.0.0.1"], ["93.184.216.34", "10.0.0.5"], []])
def test_a_host_with_any_private_address_is_refused(monkeypatch, found):
    monkeypatch.setattr(socket, "getaddrinfo", answers(*found))
    with pytest.raises(RetrievalError, match="public"):
        resolve_public("rebind.test", 80)


@pytest.mark.parametrize("host", ["localhost", "2130706433", "0x7f.1", "127.1"])
def test_loopback_spellings_are_refused(monkeypatch, host):
    monkeypatch.setattr(socket, "getaddrinfo", answers("127.0.0.1"))
    with pytest.raises(RetrievalError, match="public"):
        fetcher().get(f"http://{host}/")


def test_dns_rebinding_cannot_change_the_address(monkeypatch):
    replies = iter([answers("93.184.216.34")(), answers("127.0.0.1")()])
    monkeypatch.setattr(socket, "getaddrinfo", lambda *a, **k: next(replies))
    dialled = []

    def connect(address, *args, **kwargs):
        dialled.append(address[0])
        raise OSError

    monkeypatch.setattr(socket, "create_connection", connect)
    with pytest.raises(RetrievalError):
        fetcher(respect_robots=False).get("http://rebind.test/")
    assert dialled == ["93.184.216.34"]


def test_redirect_to_a_private_host_is_refused(site, monkeypatch):
    def resolve(host, port):
        if host != "site.test":
            raise RetrievalError(f"{host} is not a public internet address")
        return "127.0.0.1"

    monkeypatch.setattr(web_http, "resolve_public", resolve)
    site.html("/go", "", 302, Location="http://169.254.169.254/latest/meta-data/")
    with pytest.raises(RetrievalError, match="not a public"):
        fetcher().get(site.url("/go"))
    assert "/latest/meta-data/" not in [path for _, path in site.seen]


def test_redirects(site):
    site.html("/a", "", 301, Location="/b")
    site.html("/b", "<p>Arrived</p>")
    site.html("/loop", "", 302, Location="/loop")
    site.html("/file", "", 302, Location="file:///etc/passwd")
    response = fetcher().get(site.url("/a"))
    assert response.url.endswith("/b")
    with pytest.raises(RetrievalError, match="Too many"):
        fetcher().get(site.url("/loop"))
    with pytest.raises(RetrievalError, match="http"):
        fetcher().get(site.url("/file"))


def test_size_limit_and_compression_bomb(site):
    site.pages["/big"] = (200, {}, b"x" * 200_000)
    site.pages["/bomb"] = (200, {"Content-Encoding": "gzip"}, gzip.compress(b"x" * 50_000_000))
    site.pages["/gzip"] = (200, {"Content-Encoding": "gzip"}, gzip.compress(b"hello"))
    site.pages["/br"] = (200, {"Content-Encoding": "br"}, b"x")
    for path in ("/big", "/bomb"):
        with pytest.raises(RetrievalError, match="larger than"):
            fetcher().get(site.url(path))
    assert fetcher().get(site.url("/gzip")).body == b"hello"
    with pytest.raises(RetrievalError, match="encoding"):
        fetcher().get(site.url("/br"))


def test_slow_pages_and_stopping(site):
    site.pages["/slow"] = (200, {}, b"x" * 65_536 * 100)
    site.delay = 0.05
    quick = fetcher(timeout=0.3, max_bytes=100_000_000)
    with pytest.raises(RetrievalError, match=r"[Tt]imed out"):
        quick.get(site.url("/slow"))
    with pytest.raises(RetrievalError, match="Abandoned"):
        fetcher(max_bytes=100_000_000).get(site.url("/slow"), should_stop=lambda: True)


@pytest.mark.parametrize(("status", "hint"), [(403, "refused"), (404, "not found"), (429, "many")])
def test_http_errors(site, status, hint):
    site.html("/x", "", status)
    with pytest.raises(RetrievalError, match=f"{status}.*{hint}"):
        fetcher().get(site.url("/x"))


def test_robots(site):
    site.html("/public", "ok")
    site.html("/private/x", "ok")
    site.pages["/robots.txt"] = (200, {}, b"User-agent: *\nDisallow: /private/")
    reader = fetcher()
    assert reader.get(site.url("/public")).status == 200
    with pytest.raises(RetrievalError, match="automated"):
        reader.get(site.url("/private/x"))
    assert reader.get(site.url("/private/x"), check_robots=False).status == 200
    assert [p for _, p in site.seen].count("/robots.txt") == 1  # cached
    site.pages["down.test/robots.txt"] = (503, {}, b"")
    with pytest.raises(RetrievalError, match="automated"):
        reader.get(site.url("/public", host="down.test"))


def test_pages_are_cached(site):
    site.html("/p", "ok")
    reader = fetcher(respect_robots=False)
    reader.get(site.url("/p"))
    reader.get(site.url("/p#section"))
    assert len(site.seen) == 1
    uncached = fetcher(respect_robots=False, cache_seconds=0)
    uncached.get(site.url("/p"))
    uncached.get(site.url("/p"))
    assert len(site.seen) == 3


def test_cache_is_bounded():
    cache = TTLCache(60, max_items=2)
    for i in range(3):
        cache.put(i, i)
    assert [cache.get(i) for i in range(3)] == [None, 1, 2]
