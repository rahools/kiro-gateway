"""Unit tests for main.py lifespan — ACP-mode startup/shutdown."""
from __future__ import annotations

from unittest.mock import AsyncMock, patch

import pytest
from fastapi.testclient import TestClient

from kiro.acp_client import ACPClient

# Captured at import: the session-scoped ``test_client`` fixture patches
# ``ACPClient.status`` for the rest of the session once it is created.
_REAL_STATUS = ACPClient.status


async def _noop(self, *args, **kwargs):
    pass


def _status(alive: bool, initialized: bool = True) -> dict:
    return {
        "alive": alive,
        "pid": 4242 if alive else None,
        "initialized": initialized,
        "generation": 1,
        "restarts": 0,
        "sessions_since_start": 0,
        "active_prompts": 0,
        "recycle_pending": False,
    }


@pytest.fixture
def acp_client():
    with (
        patch("kiro.acp_client.ACPClient.start", new=_noop),
        patch("kiro.acp_client.ACPClient.stop", new=_noop),
        patch("kiro.acp_client.ACPClient.initialize", new=_noop),
        patch("kiro.acp_client.ACPClient.status", new=lambda self: _status(True)),
    ):
        yield


def test_lifespan_starts_and_stops(acp_client):
    """Lifespan context manager starts and stops without error."""
    from main import app
    with TestClient(app):
        pass  # startup + shutdown must not raise


def test_app_state_has_acp_client(acp_client):
    """After startup, app.state.acp_client is set."""
    from main import app
    with TestClient(app) as client:
        assert hasattr(client.app.state, "acp_client")


def test_app_state_has_shim_service(acp_client):
    """After startup, app.state.shim_service is set."""
    from main import app
    with TestClient(app) as client:
        assert hasattr(client.app.state, "shim_service")


def test_health_endpoint_returns_ok(acp_client):
    """Health endpoint returns status ok after startup."""
    from main import app
    with TestClient(app) as client:
        resp = client.get("/health")
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"


def test_health_includes_kiro_cli_status(acp_client):
    """A healthy kiro-cli yields 200 + status ok + the kiro_cli snapshot."""
    from main import app
    with TestClient(app) as client:
        client.app.state.acp_client.status = lambda: _status(True)
        resp = client.get("/health")
        assert resp.status_code == 200
        body = resp.json()
        assert body["status"] == "ok"
        assert body["mode"] == "acp-cli-bridge"
        assert "version" in body
        assert body["kiro_cli"]["alive"] is True
        assert body["kiro_cli"]["pid"] == 4242


@pytest.mark.parametrize(
    "alive,initialized", [(False, False), (False, True), (True, False)]
)
def test_health_degraded_returns_503(acp_client, alive, initialized):
    """kiro-cli dead or not initialised -> 503 + status degraded."""
    from main import app
    with TestClient(app) as client:
        client.app.state.acp_client.status = lambda: _status(alive, initialized)
        resp = client.get("/health")
        assert resp.status_code == 503
        body = resp.json()
        assert body["status"] == "degraded"
        assert body["mode"] == "acp-cli-bridge"
        assert body["kiro_cli"]["alive"] is alive
        assert body["kiro_cli"]["initialized"] is initialized


def test_health_reports_real_status_without_process():
    """With the real ``status`` and no spawned process, /health is degraded."""
    from main import app

    with (
        patch("kiro.acp_client.ACPClient.start", new=_noop),
        patch("kiro.acp_client.ACPClient.stop", new=_noop),
        patch("kiro.acp_client.ACPClient.initialize", new=_noop),
    ):
        with TestClient(app) as client:
            acp = client.app.state.acp_client
            acp.status = _REAL_STATUS.__get__(acp)
            resp = client.get("/health")
            assert resp.status_code == 503
            assert resp.json()["kiro_cli"]["alive"] is False
