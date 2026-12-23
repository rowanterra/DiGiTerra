"""The deployment profile: identity, CSRF, and request rate.

The desktop build and a shared installation have opposite defaults, so each
control is checked in both profiles. Identity here is delegation to a proxy or a
shared secret, not an account system; these tests state what that does and does
not cover.
"""

import io
import uuid
import warnings

import pytest

from core import security

warnings.filterwarnings("ignore")


@pytest.fixture
def client():
    from app import app

    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture(autouse=True)
def clean_rate_state():
    security.reset_rate_state()
    yield
    security.reset_rate_state()


def _csv():
    return io.BytesIO(b"a,b,c\n1,2,3\n4,5,6\n")


def test_desktop_profile_asks_for_nothing(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    assert not security.auth_required()
    assert not security.csrf_required()
    assert not security.rate_limit_enabled()
    r = client.post("/upload", data={"file": (_csv(), "x.csv")})
    assert r.status_code == 200


def test_server_profile_turns_on_all_three(monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    assert security.auth_required()
    assert security.csrf_required()
    assert security.rate_limit_enabled()


def test_an_unauthenticated_request_is_refused_on_the_server_profile(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    r = client.get("/")
    assert r.status_code == 401
    assert "authenticated" in r.get_json()["error"]


def test_a_proxy_header_is_read_only_from_a_listed_address(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", "0")
    # Without a trusted-proxy list the header means nothing, whoever sends it.
    r = client.get("/", headers={"X-Forwarded-User": "rowan"})
    assert r.status_code == 401
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    r = client.get("/", headers={"X-Forwarded-User": "rowan"})
    assert r.status_code == 200
    # The header must carry a name; an empty one is not an identity.
    r = client.get("/", headers={"X-Forwarded-User": "  "})
    assert r.status_code == 401


def test_a_shared_secret_authenticates_where_there_is_no_proxy(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", "0")
    monkeypatch.setenv("DIGITERRA_SHARED_SECRET", "a-long-secret-value")
    assert client.get("/", headers={"X-DiGiTerra-Token": "wrong"}).status_code == 401
    assert client.get("/", headers={"X-DiGiTerra-Token": "a-long-secret-value"}).status_code == 200


def test_csrf_is_required_for_a_write_and_not_for_a_read(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    # The subject here is the token, not the parse. The server profile would send the
    # upload through the isolated worker, which refuses outright on a platform that
    # does not enforce RLIMIT_AS, so a real 403 and a platform refusal would be
    # indistinguishable at the status code. tests/unit/test_worker.py owns that.
    monkeypatch.setenv("DIGITERRA_ISOLATE_WORK", "0")
    headers = {"X-Forwarded-User": "rowan"}
    r = client.get("/", headers=headers)
    assert r.status_code == 200
    token = client.get_cookie(security.CSRF_COOKIE_NAME).value

    # The cookie alone is not enough; the page must echo it in the header.
    r = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=headers)
    assert r.status_code == 403
    assert "CSRF" in r.get_json()["error"]

    r = client.post(
        "/upload",
        data={"file": (_csv(), "x.csv")},
        headers={**headers, security.CSRF_HEADER_NAME: token},
    )
    assert r.status_code == 200

    # A token from somewhere else does not match this browser's cookie.
    r = client.post(
        "/upload",
        data={"file": (_csv(), "x.csv")},
        headers={**headers, security.CSRF_HEADER_NAME: security.issue_csrf_token("0" * 32)},
    )
    assert r.status_code == 403


def test_the_rate_limit_refuses_a_burst_and_recovers(monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_RATE_PER_MINUTE", "60")
    monkeypatch.setenv("DIGITERRA_RATE_BURST", "5")
    key = f"test-{uuid.uuid4().hex}"
    assert all(security.rate_allow(key) for _ in range(5))
    assert not security.rate_allow(key)

    # Tokens return at the configured rate; one second buys one request at 60/min.
    import time as _time

    real = _time.monotonic()
    monkeypatch.setattr(security.time, "monotonic", lambda: real + 1.2)
    assert security.rate_allow(key)


def test_a_run_costs_more_of_the_budget_than_a_page_view(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", "0")
    monkeypatch.setenv("DIGITERRA_RATE_PER_MINUTE", "600")
    monkeypatch.setenv("DIGITERRA_RATE_BURST", "12")
    # The subject is what a run costs the bucket; the parse is only the vehicle. See
    # the note in test_csrf_is_required_for_a_write_and_not_for_a_read.
    monkeypatch.setenv("DIGITERRA_ISOLATE_WORK", "0")
    headers = {"X-Forwarded-User": "rowan"}
    # Two uploads take 20 of a 12-token bucket, so the second is refused while the
    # index page, at one token, still answers before them.
    assert client.get("/", headers=headers).status_code == 200
    first = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=headers)
    second = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=headers)
    assert first.status_code == 200
    assert second.status_code == 429


def test_static_files_and_health_are_not_gated(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    r = client.get("/static/style.css")
    assert r.status_code == 200


def test_every_response_has_the_security_headers(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    for path in ("/", "/guided", "/health"):
        r = client.get(path)
        assert r.status_code == 200, path
        assert "default-src 'self'" in r.headers["Content-Security-Policy"]
        assert "frame-ancestors 'self'" in r.headers["Content-Security-Policy"]
        assert r.headers["X-Content-Type-Options"] == "nosniff"
        assert r.headers["X-Frame-Options"] == "SAMEORIGIN"


def test_desktop_csp_allows_eval_for_the_pywebview_bridge(client, monkeypatch):
    # pywebview builds window.pywebview.api with new Function; without
    # 'unsafe-eval' the desktop Save dialog has no API to call.
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    csp = client.get("/").headers["Content-Security-Policy"]
    script_src = next(d for d in csp.split("; ") if d.startswith("script-src"))
    assert "'unsafe-eval'" in script_src


def test_server_csp_blocks_eval(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_REQUIRE_AUTH", "0")
    csp = client.get("/health").headers["Content-Security-Policy"]
    assert "'unsafe-eval'" not in csp
    assert "script-src 'self' 'unsafe-inline'" in csp


def test_health_answers_without_identity_in_the_server_profile(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.delenv("DIGITERRA_TRUSTED_PROXIES", raising=False)
    monkeypatch.delenv("DIGITERRA_SHARED_SECRET", raising=False)
    assert client.get("/health").get_json() == {"status": "ok"}
    assert client.get("/").status_code == 401


def test_the_container_files_select_the_server_profile():
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    assert "DIGITERRA_PROFILE=server" in (root / "deploy/docker/Dockerfile").read_text()
    values = (root / "deploy/helm/digiterra/values.yaml").read_text()
    assert 'DIGITERRA_PROFILE: "server"' in values
    assert "\nreplicaCount: 1\n" in values
    assert "memory: 4Gi" in values
    deployment = (root / "deploy/helm/digiterra/templates/deployment.yaml").read_text()
    assert deployment.count("path: /health") == 2
    assert "DIGITERRA_PROFILE" in deployment


# ---------------------------------------------------------------------------
# Adversarial test of 2026-12-21 on the server profile.
def _server(monkeypatch, csrf="1"):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", csrf)
    monkeypatch.setenv("DIGITERRA_ISOLATE_WORK", "0")
    monkeypatch.setenv("DIGITERRA_RATE_LIMIT", "0")


def _new_client():
    from app import app

    return app.test_client()


def _session_cookie(client):
    from core.state import SESSION_COOKIE_NAME

    return SESSION_COOKIE_NAME, client.get_cookie(SESSION_COOKIE_NAME).value


def test_one_user_cannot_use_the_session_cookie_of_another(monkeypatch):
    _server(monkeypatch, csrf="0")
    alice, bob = _new_client(), _new_client()
    as_alice, as_bob = {"X-Forwarded-User": "alice"}, {"X-Forwarded-User": "bob"}
    assert alice.post("/upload", data={"file": (_csv(), "alice.csv")}, headers=as_alice).status_code == 200
    name, value = _session_cookie(alice)
    assert alice.get("/column-types", headers=as_alice).get_json()["columns"]

    # Alice's cookie under Bob's name is refused, and Bob gets a session of his own.
    bob.set_cookie(name, value)
    answer = bob.get("/column-types", headers=as_bob)
    assert not (answer.get_json() or {}).get("columns")
    assert bob.get_cookie(name).value != value

    # The same cookie still serves Alice.
    assert alice.get("/column-types", headers=as_alice).get_json()["columns"]
    assert alice.get_cookie(name).value == value


def test_a_session_id_that_the_client_chose_is_replaced(monkeypatch):
    _server(monkeypatch, csrf="0")
    client = _new_client()
    from core.state import SESSION_COOKIE_NAME

    for planted in ("0" * 32, "0" * 32 + "." + "0" * 32):
        client.set_cookie(SESSION_COOKIE_NAME, planted)
        assert client.get("/", headers={"X-Forwarded-User": "alice"}).status_code == 200
        issued = client.get_cookie(SESSION_COOKIE_NAME).value
        assert issued != planted and not issued.startswith("0" * 32)
        assert security.read_signed_session(issued, "alice")
        assert security.read_signed_session(issued, "bob") is None


def test_a_refused_request_sets_no_cookie(monkeypatch):
    _server(monkeypatch)
    answer = _new_client().get("/")
    assert answer.status_code == 401
    assert "Set-Cookie" not in answer.headers


def test_a_cookie_and_header_that_the_client_chose_fail_the_csrf_check(monkeypatch):
    _server(monkeypatch)
    client = _new_client()
    headers = {"X-Forwarded-User": "alice"}
    assert client.get("/", headers=headers).status_code == 200
    real = client.get_cookie(security.CSRF_COOKIE_NAME).value

    client.set_cookie(security.CSRF_COOKIE_NAME, "chosen")
    tossed = client.post(
        "/upload", data={"file": (_csv(), "x.csv")}, headers={**headers, security.CSRF_HEADER_NAME: "chosen"}
    )
    assert tossed.status_code == 403
    form = client.post("/upload", data={"file": (_csv(), "x.csv"), "csrf_token": "chosen"}, headers=headers)
    assert form.status_code == 403
    # The server wrote the real token back over the chosen cookie.
    assert client.get_cookie(security.CSRF_COOKIE_NAME).value == real
    good = client.post(
        "/upload", data={"file": (_csv(), "x.csv")}, headers={**headers, security.CSRF_HEADER_NAME: real}
    )
    assert good.status_code == 200

    # The token of one session does not pass in another session.
    other = _new_client()
    assert other.get("/", headers=headers).status_code == 200
    crossed = other.post(
        "/upload", data={"file": (_csv(), "x.csv")}, headers={**headers, security.CSRF_HEADER_NAME: real}
    )
    assert crossed.status_code == 403


def test_the_server_answers_only_to_its_listed_host_names(monkeypatch):
    _server(monkeypatch, csrf="0")
    monkeypatch.setenv("DIGITERRA_ALLOWED_HOSTS", "digiterra.example, .lab.example")
    client = _new_client()
    user = {"X-Forwarded-User": "alice"}
    assert client.get("/", headers={**user, "Host": "digiterra.example"}).status_code == 200
    assert client.get("/", headers={**user, "Host": "a.lab.example:8443"}).status_code == 200
    refused = client.get("/download//x", headers={**user, "Host": "evil.example"})
    assert refused.status_code == 400
    assert "Location" not in refused.headers
    # The container probe has no host name to send.
    assert client.get("/health", headers={"Host": "10.1.2.3:5000"}).status_code == 200


def test_the_desktop_profile_answers_only_to_a_loopback_host(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    assert client.get("/", headers={"Host": "127.0.0.1:55307"}).status_code == 200
    assert client.get("/", headers={"Host": "localhost:5000"}).status_code == 200
    assert client.get("/", headers={"Host": "[::1]:5000"}).status_code == 200
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 400
    monkeypatch.setenv("DIGITERRA_ALLOWED_HOSTS", "*")
    assert client.get("/", headers={"Host": "evil.example"}).status_code == 200


def test_a_write_from_another_origin_is_refused_on_the_desktop_profile(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    host = {"Host": "127.0.0.1:55307"}
    foreign = client.post(
        "/upload", data={"file": (_csv(), "x.csv")}, headers={**host, "Origin": "https://evil.example"}
    )
    assert foreign.status_code == 403
    sandboxed = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers={**host, "Origin": "null"})
    assert sandboxed.status_code == 403
    own = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers={**host, "Origin": "http://127.0.0.1:55307"})
    assert own.status_code == 200
    no_origin = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=host)
    assert no_origin.status_code == 200


def test_the_rate_limit_counts_the_client_that_a_listed_proxy_names(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "server")
    monkeypatch.setenv("DIGITERRA_REQUIRE_CSRF", "0")
    monkeypatch.setenv("DIGITERRA_SHARED_SECRET", "a-long-secret-value")
    monkeypatch.setenv("DIGITERRA_RATE_PER_MINUTE", "60")
    monkeypatch.setenv("DIGITERRA_RATE_BURST", "3")
    token = {"X-DiGiTerra-Token": "a-long-secret-value"}

    # No listed proxy: the header is ignored, and every request counts for the peer.
    codes = [client.get("/models", headers={**token, "X-Forwarded-For": f"10.0.0.{i}"}).status_code for i in range(5)]
    assert codes == [200, 200, 200, 429, 429]

    # A listed proxy: each client address has a bucket of its own.
    security.reset_rate_state()
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1/32")
    first = [
        client.get("/models", headers={**token, "X-Forwarded-For": "6.6.6.6, 10.0.0.1"}).status_code for _ in range(4)
    ]
    assert first == [200, 200, 200, 429]
    assert client.get("/models", headers={**token, "X-Forwarded-For": "10.0.0.2"}).status_code == 200
    # The entry the proxy wrote is the last one; an earlier entry comes from the client.
    assert client.get("/models", headers={**token, "X-Forwarded-For": "10.0.0.9, 10.0.0.1"}).status_code == 429


def test_the_container_command_keeps_the_forwarded_headers_that_a_listed_proxy_sends():
    """waitress removes X-Forwarded-For and X-Forwarded-Host by default.

    Behind a proxy that replaces Host, each write then got a 403 answer.
    """
    import json
    import re
    from pathlib import Path

    from waitress.adjustments import Adjustments

    text = Path("deploy/docker/Dockerfile").read_text(encoding="utf-8")
    command = json.loads(re.search(r"^CMD (\[.*\])$", text, re.M).group(1))
    assert command[0] == "waitress-serve"
    options, _ = Adjustments.parse_args(command[1:])
    options = {key: value for key, value in options.items() if key not in ("help", "call")}
    assert Adjustments(**options).clear_untrusted_proxy_headers is False
    documented = Path("docs/CONFIGURATION.md").read_text(encoding="utf-8")
    assert "--no-clear-untrusted-proxy-headers app:app" in documented


def test_the_forwarded_host_counts_only_from_a_listed_proxy(client, monkeypatch):
    monkeypatch.setenv("DIGITERRA_PROFILE", "desktop")
    headers = {
        "Host": "127.0.0.1:55307",
        "Origin": "https://digiterra.example.com",
        "X-Forwarded-Host": "digiterra.example.com",
    }
    forged = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=headers)
    assert forged.status_code == 403
    monkeypatch.setenv("DIGITERRA_TRUSTED_PROXIES", "127.0.0.1")
    proxied = client.post("/upload", data={"file": (_csv(), "x.csv")}, headers=headers)
    assert proxied.status_code == 200


def test_the_helm_template_passes_every_env_value_of_the_chart_to_the_container():
    """DIGITERRA_ALLOWED_HOSTS was in values.yaml and not in the template, so the host check was off."""
    import re
    from pathlib import Path

    root = Path(__file__).resolve().parents[2]
    values = (root / "deploy/helm/digiterra/values.yaml").read_text().split("\nenv:\n", 1)[1]
    names = []
    for line in values.splitlines():
        if line and not line.startswith(" "):
            break
        found = re.match(r"^  ([A-Z][A-Z0-9_]*):", line)
        if found:
            names.append(found.group(1))
    assert "DIGITERRA_ALLOWED_HOSTS" in names and "DIGITERRA_TRUSTED_PROXIES" in names
    template = (root / "deploy/helm/digiterra/templates/deployment.yaml").read_text()
    for name in names:
        assert f"- name: {name}\n" in template, name
        assert f"{{{{ .Values.env.{name} | quote }}}}" in template, name
