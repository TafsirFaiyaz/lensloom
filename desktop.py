"""LensLoom Native Desktop Application (Windows Edge WebView2 / Linux GTK).

Runs the offline FastAPI engine embedded inside a dedicated native desktop
window on an ephemeral loopback port (``127.0.0.1:<free_port>``) with native
OS folder dialogs, zero browser chrome, and automatic server shutdown when
the application window closes.
"""

from __future__ import annotations

import logging
import socket
import sys
import threading
import time
from pathlib import Path

import httpx
import uvicorn

from app import create_app
from organizer.config import DEFAULT_CONFIG_PATH

logger = logging.getLogger(__name__)

PROJECT_ROOT = Path(__file__).resolve().parent


def find_free_loopback_port() -> int:
    """Bind an ephemeral loopback socket to reserve a free local TCP port."""
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


class EmbeddedServer:
    """Runs LensLoom's FastAPI backend in a background thread bound to 127.0.0.1."""

    def __init__(
        self,
        *,
        db_path: str | Path = "data/organizer.db",
        config_path: str | Path = DEFAULT_CONFIG_PATH,
        thumbs_dir: str | Path = "data/thumbs",
        manifests_dir: str | Path = "manifests",
        port: int | None = None,
    ) -> None:
        self.port = port or find_free_loopback_port()
        self.base_url = f"http://127.0.0.1:{self.port}"
        self.fastapi_app = create_app(
            db_path=db_path,
            config_path=config_path,
            thumbs_dir=thumbs_dir,
            manifests_dir=manifests_dir,
        )
        config = uvicorn.Config(
            app=self.fastapi_app,
            host="127.0.0.1",
            port=self.port,
            log_level="warning",
            access_log=False,
        )
        self._server = uvicorn.Server(config)
        # Disable Uvicorn signal handlers so the GUI event loop owns signals.
        self._server.install_signal_handlers = lambda: None  # type: ignore[method-assign]
        self._thread: threading.Thread | None = None

    def start(self, *, timeout_seconds: float = 10.0) -> None:
        self._thread = threading.Thread(
            target=self._server.run,
            name="lensloom-embedded-api",
            daemon=True,
        )
        self._thread.start()

        deadline = time.monotonic() + timeout_seconds
        health_url = f"{self.base_url}/api/health"
        while time.monotonic() < deadline:
            try:
                resp = httpx.get(health_url, timeout=0.5)
                if resp.status_code == 200:
                    return
            except Exception:
                pass
            time.sleep(0.08)

        raise RuntimeError(f"LensLoom embedded backend failed to start on {self.base_url}")

    def stop(self, *, join_timeout: float = 3.0) -> None:
        self._server.should_exit = True
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=join_timeout)


class DesktopBridge:
    """JS-to-Python native desktop bridge exposed at ``window.pywebview.api``."""

    def __init__(self) -> None:
        self._window = None

    def attach_window(self, window) -> None:
        self._window = window

    def select_folder(self, title: str = "Select Folder") -> str:
        """Open the native OS folder dialog via pywebview."""
        if self._window is None:
            return ""
        import webview

        dialog_type = getattr(webview, "FileDialog", None)
        mode = dialog_type.FOLDER if dialog_type is not None else webview.FOLDER_DIALOG
        result = self._window.create_file_dialog(mode)
        if not result:
            return ""
        if isinstance(result, (list, tuple)):
            return str(result[0]) if result else ""
        return str(result)

    def is_desktop(self) -> bool:
        return True


def launch_desktop(
    *,
    db_path: str | Path = "data/organizer.db",
    config_path: str | Path = DEFAULT_CONFIG_PATH,
    debug: bool = False,
) -> int:
    """Start the embedded backend and open the native LensLoom desktop window."""
    import webview

    # Ensure standard gitignored local directories exist.
    for folder in (PROJECT_ROOT / "data" / "me_refs", PROJECT_ROOT / "data" / "people_refs"):
        folder.mkdir(parents=True, exist_ok=True)

    server = EmbeddedServer(
        db_path=PROJECT_ROOT / db_path if not Path(db_path).is_absolute() else db_path,
        config_path=config_path,
        thumbs_dir=PROJECT_ROOT / "data" / "thumbs",
        manifests_dir=PROJECT_ROOT / "manifests",
    )
    bridge = DesktopBridge()

    server.start()
    try:
        window = webview.create_window(
            title="LensLoom — Offline Image Organizer",
            url=server.base_url,
            js_api=bridge,
            width=1420,
            height=900,
            min_size=(1024, 680),
            background_color="#0e1116",
            text_select=True,
        )
        bridge.attach_window(window)

        gui_backend = "edgechromium" if sys.platform == "win32" else None
        icon_path = PROJECT_ROOT / "static" / "lensloom.ico"
        start_kwargs: dict[str, object] = {"debug": debug}
        if gui_backend is not None:
            start_kwargs["gui"] = gui_backend
        if icon_path.is_file():
            start_kwargs["icon"] = str(icon_path)

        webview.start(**start_kwargs)
    finally:
        server.stop()

    return 0


def main() -> int:
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    debug = "--debug" in sys.argv
    return launch_desktop(debug=debug)


if __name__ == "__main__":
    raise SystemExit(main())
