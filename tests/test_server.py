"""The HTTP API, through Starlette's in-process client."""

from __future__ import annotations

import time

import pytest

pytest.importorskip("fastapi")

from fastapi.testclient import TestClient

from thinkairson import ConfigurationError, ThinkAirson, ThinkAirsonConfig
from thinkairson.server import ServerSettings, create_app, main

KEY = "correct-horse-battery"
DOCS = [{"text": "Hosting costs 40 dollars per month.", "title": "Offer"}]


@pytest.fixture
def serve():
    opened = []

    def start(engine=None, **settings):
        client = TestClient(create_app(engine, settings), base_url="http://127.0.0.1:8765")
        opened.append(client)
        return client.__enter__()

    yield start
    for client in opened:
        client.__exit__(None, None, None)


def finish(client, reply, **options):
    assert reply.status_code == 202, reply.text
    url = f"/research/{reply.json()['id']}"
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        if client.get(f"{url}/status", **options).json()["state"] not in ("queued", "running"):
            return client.get(url, **options)
        time.sleep(0.02)
    raise AssertionError("job did not finish")


def test_research_round_trip(serve):
    client = serve()
    reply = finish(
        client, client.post("/research", json={"question": "hosting cost?", "documents": DOCS})
    )
    body = reply.json()
    assert reply.status_code == 200
    assert body["status"] == "completed"
    assert body["evidence"][0]["quote"] == DOCS[0]["text"]
    report = client.get(f"/research/{body['id']}/report")
    assert report.headers["content-type"].startswith("text/markdown")
    assert "# Research Report" in report.text
    page = client.get(f"/research/{body['id']}/report?format=html")
    assert page.headers["content-type"].startswith("text/html")
    assert "default-src 'none'" in page.headers["content-security-policy"]
    assert client.get(f"/research/{body['id']}/report?format=exe").status_code == 422
    assert client.post(f"/research/{body['id']}/cancel").status_code == 409
    assert client.delete(f"/research/{body['id']}").status_code == 204
    for path in ("", "/status", "/report"):
        assert client.get(f"/research/{body['id']}{path}").status_code == 404


def test_verify_compare_plan_analyze_health(serve):
    client = serve()
    body = {"claims": ["Hosting costs 90 dollars per month."], "documents": DOCS}
    done = finish(client, client.post("/research/verify", json=body))
    assert done.json()["claims"][0]["status"] == "contradicted"
    assert client.get(f"/research/{done.json()['id']}/report").status_code == 409
    two = [{"text": "Redis costs $30. Memcached costs $15."}]
    done = finish(
        client,
        client.post(
            "/research/compare",
            json={
                "options": ["Redis", "Memcached"],
                "criteria": ["cost", {"name": "risk", "weight": 2}],
                "documents": two,
            },
        ),
    )
    assert done.json()["comparison"]["options"][0]["name"] == "Memcached"
    plan = client.post("/research/plan", json={"question": "hosting cost?"})
    assert plan.json()["tasks"]
    assert client.post("/research/analyze", json={"documents": DOCS}).json()["summary"]
    assert client.get("/health").json()["status"] == "ok"


def test_bad_requests_get_clear_errors_without_echo(serve):
    client = serve()
    secret = "PRIVATE-TEXT"
    cases = [
        ("/research", {"question": ""}, 422),
        ("/research", {"question": "   "}, 422),
        ("/research", {"question": "x", "depth": secret}, 422),
        ("/research", {"question": "x", "documents": ["C:/Windows/win.ini"]}, 422),
        ("/research", {"question": "x", "path": secret}, 422),
        ("/research", {"question": "x", "urls": ["https://example.com"]}, 400),  # offline
        ("/research/verify", {"claims": []}, 422),
        ("/research/compare", {"options": ["a1"], "criteria": ["cost"]}, 422),
        ("/research/analyze", {}, 422),
    ]
    for path, body, status in cases:
        reply = client.post(path, json=body)
        assert reply.status_code == status, (path, body, reply.text)
        assert set(reply.json()["error"]) == {"type", "message"}
        assert secret not in reply.text
    assert client.get("/research/nope").json()["error"]["type"] == "RequestError"
    # A web page can send text/plain across origins without asking first.
    plain = client.post(
        "/research", content='{"question":"x"}', headers={"Content-Type": "text/plain"}
    )
    assert plain.status_code == 422


def test_api_key(serve):
    client = serve(api_key=KEY)
    assert client.get("/health").status_code == 200
    assert client.get("/openapi.json").status_code == 401
    for headers in ({}, {"X-API-Key": "wrong"}, {"Authorization": f"Basic {KEY}"}):
        reply = client.post("/research/plan", json={"question": "x y"}, headers=headers)
        assert reply.status_code == 401
        assert KEY not in reply.text
    for headers in ({"X-API-Key": KEY}, {"Authorization": f"Bearer {KEY}"}):
        reply = client.post("/research/plan", json={"question": "x y"}, headers=headers)
        assert reply.status_code == 200
    codes = {
        client.get("/research/x", headers={"X-API-Key": f"g{n}"}).status_code for n in range(30)
    }
    assert codes == {401, 429}


def test_host_header_must_be_local_without_a_key(serve):
    client = serve()
    for host, status in (
        ("evil.test", 400),
        ("127.0.0.1.evil.test", 400),
        ("localhost:99", 200),
        ("[::1]:99", 200),
        ("", 400),
    ):
        assert client.get("/health", headers={"Host": host}).status_code == status, host


def test_size_and_rate_limits(serve):
    client = serve(max_request_bytes=1_000, submissions_per_minute=3)
    big = b'{"question":"' + b"x" * 2_000 + b'"}'
    assert client.post("/research", content=big).status_code == 413
    # Without a declared length the bytes are counted as they arrive.
    assert client.post("/research", content=iter([big[:900], big[900:]])).status_code == 413
    assert client.post("/research/plan", json={"question": "x y"}).status_code == 200
    limited = client.post("/research/plan", json={"question": "x y"})
    assert limited.status_code == 429
    assert int(limited.headers["retry-after"]) >= 1
    assert client.get("/health").status_code == 200  # reading has its own limit


def test_cors_is_off_unless_configured(serve):
    ask = {"Origin": "https://app.test", "Access-Control-Request-Method": "POST"}
    assert "access-control-allow-origin" not in serve().options("/research", headers=ask).headers
    client = serve(cors_origins=["https://app.test"], api_key=KEY)
    allowed = client.options("/research", headers=ask)
    assert allowed.headers["access-control-allow-origin"] == "https://app.test"
    ask["Origin"] = "https://evil.test"
    assert "access-control-allow-origin" not in client.options("/research", headers=ask).headers


def test_server_paths_are_hidden_and_history_survives(serve, proposals, tmp_path):
    settings = {"database_path": tmp_path / "h.sqlite3"}
    with ThinkAirson(settings) as tw:
        tw.add_documents(proposals)
        old = tw.research("hosting cost?")
        client = serve(tw)
        assert client.get(f"/research/{old.id}/status").json()["outcome"] == "completed"
        for path in ("", "/report"):
            text = client.get(f"/research/{old.id}{path}").text
            assert "proposal_a.md" in text.replace("\\", "")  # Markdown escapes the _
            assert tmp_path.name not in text
        new = finish(client, client.post("/research", json={"question": "hosting cost?"}))
        assert tmp_path.name not in new.text
        assert new.json()["sources"]


def test_unexpected_errors_reveal_nothing(serve, monkeypatch):
    tw = ThinkAirson()
    monkeypatch.setattr(tw, "plan", lambda *_, **__: 1 / 0)
    app = create_app(tw)
    with TestClient(app, base_url="http://localhost", raise_server_exceptions=False) as client:
        reply = client.post("/research/plan", json={"question": "x y"})
    assert reply.status_code == 500
    assert "ZeroDivision" not in reply.text


def test_settings_and_command_line(monkeypatch, capsys, proposals):
    env = {
        "THINKAIRSON_SERVER_API_KEY": KEY,
        "THINKAIRSON_SERVER_CORS_ORIGINS": "https://a, https://b",
    }
    settings = ServerSettings.from_env(env)
    assert settings.cors_origins == ("https://a", "https://b")
    assert KEY not in repr(settings)
    assert (
        ThinkAirsonConfig.from_env(env) == ThinkAirsonConfig()
    )  # not mistaken for engine settings
    with pytest.raises(ConfigurationError) as error:
        ServerSettings.load({"api_key": "short-one"})
    assert "short-one" not in str(error.value)

    calls = []

    def run(app, **options):
        calls.append(options)

    assert main(["--host", "0.0.0.0"], run) == 2  # noqa: S104
    assert "API_KEY" in capsys.readouterr().err
    monkeypatch.setenv("THINKAIRSON_SERVER_API_KEY", KEY)
    assert main(["--host", "0.0.0.0", "--documents", str(proposals[0])], run) == 0  # noqa: S104
    assert calls[0]["port"] == 8765
