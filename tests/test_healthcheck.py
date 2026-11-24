"""The Docker health check fails when the agent nears its open-file limit."""
from app import healthcheck


def test_well_under_the_limit_is_healthy():
    ok, detail = healthcheck.fd_verdict(97, 1024)
    assert ok
    assert detail == "97 of 1024 file descriptors open"


def test_near_the_limit_is_unhealthy():
    # Production on 2026-11-23: 1,013 of 1,024, and every new handshake hung.
    ok, detail = healthcheck.fd_verdict(1013, 1024)
    assert not ok
    assert detail == "1013 of 1024 file descriptors open"


def test_unknown_counts_do_not_fail_the_check():
    assert healthcheck.fd_verdict(None, 1024)[0]
    assert healthcheck.fd_verdict(500, None)[0]


def test_reads_the_soft_limit_from_proc(tmp_path, monkeypatch):
    limits = tmp_path / "limits"
    limits.write_text(
        "Limit                     Soft Limit           Hard Limit           Units     \n"
        "Max open files            1024                 524288               files     \n"
    )
    real_open = open
    monkeypatch.setattr(
        "builtins.open",
        lambda path, *a, **k: real_open(limits if path == "/proc/1/limits" else path, *a, **k),
    )
    assert healthcheck.soft_fd_limit() == 1024


def test_main_reports_a_closed_port(monkeypatch, capsys):
    monkeypatch.setattr(healthcheck, "port_accepts", lambda *a, **k: False)
    assert healthcheck.main() == 1
    assert "does not accept" in capsys.readouterr().out


def test_main_needs_health_to_answer_200(monkeypatch, capsys):
    monkeypatch.setattr(healthcheck, "port_accepts", lambda *a, **k: True)
    monkeypatch.setattr(healthcheck, "health_status", lambda *a, **k: 401)
    assert healthcheck.main() == 1
    assert "GET /health answered 401" in capsys.readouterr().out


def test_main_is_healthy_when_health_answers_and_descriptors_are_left(monkeypatch):
    monkeypatch.setattr(healthcheck, "port_accepts", lambda *a, **k: True)
    monkeypatch.setattr(healthcheck, "health_status", lambda *a, **k: 200)
    monkeypatch.setattr(healthcheck, "open_fd_count", lambda *a, **k: 10)
    monkeypatch.setattr(healthcheck, "soft_fd_limit", lambda *a, **k: 1024)
    assert healthcheck.main() == 0


def test_health_status_sends_the_local_token(monkeypatch):
    import http.server
    import threading

    seen = {}

    class Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self):  # noqa: N802
            seen["token"] = self.headers.get("X-BESSER-Local-Token")
            self.send_response(200 if seen["token"] == "s3cret" else 401)
            self.end_headers()

        def log_message(self, *args):
            pass

    server = http.server.HTTPServer(("localhost", 0), Handler)
    threading.Thread(target=server.handle_request, daemon=True).start()
    monkeypatch.setenv("BESSER_LOCAL_TOKEN", "s3cret")
    try:
        assert healthcheck.health_status(server.server_address[1]) == 200
    finally:
        server.server_close()
    assert seen["token"] == "s3cret"
