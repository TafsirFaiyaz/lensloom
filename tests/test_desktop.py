"""Unit tests for LensLoom's native desktop shell (desktop.py) and icon builder."""

from pathlib import Path

import httpx

from desktop import DesktopBridge, EmbeddedServer, find_free_loopback_port
from scripts.create_shortcut import generate_icon


def test_embedded_server_starts_on_free_loopback_port_and_shuts_down(tmp_path: Path) -> None:
    port = find_free_loopback_port()
    assert 1024 <= port <= 65535

    server = EmbeddedServer(
        db_path=tmp_path / "data" / "test.db",
        thumbs_dir=tmp_path / "data" / "thumbs",
        manifests_dir=tmp_path / "manifests",
        port=port,
    )
    server.start(timeout_seconds=10.0)
    try:
        resp = httpx.get(f"{server.base_url}/api/health", timeout=2.0)
        assert resp.status_code == 200
        assert resp.json()["status"] == "ok"

        html = httpx.get(server.base_url, timeout=2.0)
        assert html.status_code == 200
        assert "LensLoom" in html.text
    finally:
        server.stop()


def test_desktop_bridge_select_folder_and_icon_generation(tmp_path: Path) -> None:
    class FakeWindow:
        def create_file_dialog(self, mode):
            return (r"C:\Users\demo\Pictures",)

    bridge = DesktopBridge()
    assert bridge.is_desktop() is True
    assert bridge.select_folder() == ""

    bridge.attach_window(FakeWindow())
    assert bridge.select_folder("Pick Photos") == r"C:\Users\demo\Pictures"

    ico_path = generate_icon(tmp_path / "lensloom.ico")
    assert ico_path.is_file()
    assert ico_path.stat().st_size > 500
