"""The web server of the container, and the access line of the server profile."""

import http.client
import logging
import socket
import threading
from pathlib import Path

import pytest

from app import app
from core.flask_app import access_line

ROOT = Path(__file__).resolve().parents[2]


def test_requirements_and_the_dockerfile_name_waitress():
    requirements = (ROOT / "requirements.txt").read_text(encoding="utf-8")
    assert "waitress==" in requirements and "gunicorn" not in requirements
    command = [
        line
        for line in (ROOT / "deploy/docker/Dockerfile").read_text(encoding="utf-8").splitlines()
        if line.startswith("CMD")
    ]
    assert len(command) == 1
    assert '"waitress-serve"' in command[0] and '"--threads=8"' in command[0] and '"app:app"' in command[0]
    assert '"--connection-limit=1000"' in command[0]


def test_connections_that_do_not_finish_their_request_leave_the_threads_free():
    from waitress.server import create_server

    threads = 2
    server = create_server(app, host="127.0.0.1", port=0, threads=threads)
    port = server.effective_port
    runner = threading.Thread(target=server.run, daemon=True)
    runner.start()
    slow = []
    try:
        # Four times as many unfinished requests as the server has threads.
        for _ in range(threads * 4):
            connection = socket.create_connection(("127.0.0.1", port), timeout=5)
            connection.send(b"GET /health HTTP/1.1\r\nHost: 127.0.0.1\r\n")
            slow.append(connection)
        for _ in range(3):
            client = http.client.HTTPConnection("127.0.0.1", port, timeout=5)
            client.request("GET", "/health")
            answer = client.getresponse()
            answer.read()
            client.close()
            assert answer.status == 200
    finally:
        for connection in slow:
            connection.close()
        server.close()


def test_the_access_line_has_the_identity_and_no_query_or_control_characters():
    line = access_line("10.0.0.5", "alice", "GET", "/download/a\r\nb.csv", 200, 512)
    assert line == '10.0.0.5 alice "GET /download/ab.csv" 200 512'
    assert access_line(None, None, "GET", "/", 200, None) == '- - "GET /" 200 -'


@pytest.mark.parametrize("profile, setting, expected", [("server", "1", 1), ("server", "0", 0), ("desktop", "1", 0)])
def test_the_server_profile_writes_one_access_line_for_a_request(monkeypatch, caplog, profile, setting, expected):
    monkeypatch.setenv("DIGITERRA_PROFILE", profile)
    monkeypatch.setenv("DIGITERRA_REQUIRE_AUTH", "0")
    monkeypatch.setenv("DIGITERRA_ACCESS_LOG", setting)
    monkeypatch.setenv("DIGITERRA_ALLOWED_HOSTS", "*")
    app.config["TESTING"] = True
    with caplog.at_level(logging.INFO, logger="digiterra.access"), app.test_client() as client:
        assert client.get("/health?token=secret").status_code == 200
    lines = [r.getMessage() for r in caplog.records if r.name == "digiterra.access"]
    assert len(lines) == expected
    if expected:
        assert '"GET /health" 200' in lines[0] and "secret" not in lines[0]
