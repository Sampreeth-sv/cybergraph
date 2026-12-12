import pytest

import app as app_module
from modules.auth_manager import AuthManager


@pytest.fixture
def clients(tmp_path, monkeypatch):
    monkeypatch.setenv("CYBERGRAPH_CAPTURE_ENABLED", "0")
    monkeypatch.setenv(
        "CYBERGRAPH_ADMIN_TOKEN",
        "test-admin-token-with-at-least-32-characters",
    )
    monkeypatch.setenv("CYBERGRAPH_ACCESS_DB", str(tmp_path / "access.db"))
    monkeypatch.setenv("CYBERGRAPH_INCIDENT_DB", str(tmp_path / "incidents.db"))
    monkeypatch.setenv("CYBERGRAPH_COOKIE_SECURE", "0")
    monkeypatch.setattr(app_module, "auth_manager", AuthManager())
    monkeypatch.setattr(app_module, "_access_control_store", None)
    monkeypatch.setattr(app_module, "_incident_database", None)
    with app_module.state_lock:
        app_module._authorized_monitored_devices.clear()
        app_module._pending_device_requests.clear()
        app_module._discovered_lan_hosts.clear()
        app_module.shared_state["evals"] = []
        app_module.shared_state["synthetic_evals"] = []
        app_module.shared_state["response_actions"] = []
        app_module.shared_state["source_metrics"] = {}
    app_module.app.config.update(TESTING=True)
    return app_module.app.test_client(), app_module.app.test_client()
