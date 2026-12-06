"""Local HTTP + MJPEG dashboard server for SLEEPWATCH AI Phase 5."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import urlparse

from sleepwatch.dashboard.monitor_service import (
    MonitoringError,
    MonitoringService,
    MonitoringStateError,
)
from sleepwatch.dashboard.session_store import CorruptedSessionError

WEB_DIR = Path(__file__).resolve().parent / "web"

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _make_handler_class(
    service: MonitoringService,
    web_dir: Path,
    shutdown_event: threading.Event | None = None,
) -> type[BaseHTTPRequestHandler]:
    stop_signal = shutdown_event or threading.Event()

    class DashboardRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
            # Suppress noisy per-request console logs during polling & tests
            return

        def _send_bytes(
            self,
            status: int,
            content_type: str,
            body: bytes,
            extra_headers: dict[str, str] | None = None,
        ) -> None:
            self.send_response(status)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            if extra_headers:
                for k, v in extra_headers.items():
                    self.send_header(k, v)
            self.end_headers()
            self.wfile.write(body)

        def _send_json(self, status: int, payload: Any) -> None:
            body = json.dumps(payload).encode("utf-8")
            self._send_bytes(status, "application/json; charset=utf-8", body)

        def _read_json_body(self) -> dict[str, Any]:
            raw_len = self.headers.get("Content-Length")
            if not raw_len:
                return {}
            length = int(raw_len)
            if length <= 0:
                return {}
            raw = self.rfile.read(length)
            data = json.loads(raw.decode("utf-8"))
            if not isinstance(data, dict):
                raise ValueError("JSON request body must be an object.")
            return data

        def _serve_static(self, filename: str) -> None:
            safe_name = Path(filename).name
            if safe_name != filename or not safe_name:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": "Invalid static path."})
                return
            target = (web_dir / safe_name).resolve()
            if not target.is_file() or target.parent != web_dir.resolve():
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Asset not found."})
                return
            ctype = _CONTENT_TYPES.get(target.suffix.lower(), "application/octet-stream")
            self._send_bytes(HTTPStatus.OK, ctype, target.read_bytes())

        def _serve_mjpeg_stream(self) -> None:
            self.send_response(HTTPStatus.OK)
            self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
            self.send_header("Cache-Control", "no-store, no-cache, must-revalidate")
            self.send_header("Connection", "close")
            self.end_headers()

            last_seq = -1
            try:
                while not stop_signal.is_set() and service.is_streaming_active():
                    seq, jpeg_bytes = service.get_latest_jpeg()
                    if jpeg_bytes is not None and seq != last_seq:
                        last_seq = seq
                        part = (
                            b"--frame\r\n"
                            b"Content-Type: image/jpeg\r\n"
                            + f"Content-Length: {len(jpeg_bytes)}\r\n\r\n".encode("ascii")
                            + jpeg_bytes
                            + b"\r\n"
                        )
                        self.wfile.write(part)
                        self.wfile.flush()
                    time.sleep(0.03)
            except (BrokenPipeError, ConnectionResetError, ConnectionAbortedError, OSError):
                return

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            if path == "/":
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return
            if path == "/api/state":
                self._send_json(HTTPStatus.OK, service.get_state_snapshot())
                return
            if path == "/api/settings":
                self._send_json(HTTPStatus.OK, service.get_settings_snapshot())
                return
            if path == "/api/audio":
                self._send_json(HTTPStatus.OK, service.get_audio_status())
                return
            if path == "/api/stream":
                self._serve_mjpeg_stream()
                return
            if path == "/api/sessions":
                valid, corrupted = service.session_store.list_sessions_report()
                self._send_json(
                    HTTPStatus.OK,
                    {"sessions": valid, "corrupted_sessions": corrupted},
                )
                return
            if path.startswith("/api/sessions/"):
                parts = [p for p in path[len("/api/sessions/"):].split("/") if p]
                try:
                    if len(parts) == 1:
                        summary, timeline = service.session_store.load_session(parts[0])
                        self._send_json(HTTPStatus.OK, {"summary": summary, "timeline": timeline})
                        return
                    if len(parts) == 3 and parts[1] == "export" and parts[2] == "csv":
                        csv_bytes = service.session_store.read_session_csv_bytes(parts[0])
                        self._send_bytes(
                            HTTPStatus.OK,
                            "text/csv; charset=utf-8",
                            csv_bytes,
                            extra_headers={
                                "Content-Disposition": f'attachment; filename="{parts[0]}_timeline.csv"'
                            },
                        )
                        return
                    if len(parts) == 3 and parts[1] == "export" and parts[2] == "json":
                        json_bytes = service.session_store.read_session_json_bytes(parts[0])
                        self._send_bytes(
                            HTTPStatus.OK,
                            "application/json; charset=utf-8",
                            json_bytes,
                            extra_headers={
                                "Content-Disposition": f'attachment; filename="{parts[0]}_report.json"'
                            },
                        )
                        return
                except (CorruptedSessionError, json.JSONDecodeError) as exc:
                    self._send_json(HTTPStatus.UNPROCESSABLE_ENTITY, {"error": str(exc)})
                    return
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                    return
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                    return
                except OSError as exc:
                    self._send_json(
                        HTTPStatus.INTERNAL_SERVER_ERROR,
                        {"error": f"Session storage read/export error: {exc}"},
                    )
                    return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except (json.JSONDecodeError, ValueError) as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON body: {exc}"})
                return

            if path == "/api/monitoring/start":
                cam_idx = body.get("camera_index")
                try:
                    session_id = service.start(camera_index=cam_idx)
                    self._send_json(
                        HTTPStatus.OK,
                        {"session_id": session_id, "state": service.get_state_snapshot()},
                    )
                except MonitoringStateError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (MonitoringError, ValueError) as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return

            if path == "/api/monitoring/stop":
                summary = service.stop()
                self._send_json(
                    HTTPStatus.OK,
                    {"summary": summary, "state": service.get_state_snapshot()},
                )
                return

            if path == "/api/settings":
                try:
                    updated = service.update_settings(
                        camera_index=body.get("camera_index"),
                        ml_enabled=body.get("ml_enabled"),
                        ml_model_name=body.get("ml_model_name"),
                    )
                    self._send_json(HTTPStatus.OK, updated)
                except MonitoringStateError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/audio/settings":
                allowed = {
                    "audio_enabled",
                    "muted",
                    "warning_volume",
                    "critical_volume",
                    "speech_enabled",
                    "speech_cooldown_ms",
                    "speech_voice",
                }
                unknown_keys = sorted(set(body.keys()) - allowed)
                if unknown_keys:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Unsupported or locked field(s): {', '.join(unknown_keys)}"},
                    )
                    return
                if not body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Provide at least one audio setting field."},
                    )
                    return
                if any(val is None and key != "speech_voice" for key, val in body.items()):
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Audio setting values cannot be null."},
                    )
                    return
                try:
                    updated_audio = service.update_audio_settings(
                        audio_enabled=body.get("audio_enabled"),
                        muted=body.get("muted"),
                        warning_volume=body.get("warning_volume"),
                        critical_volume=body.get("critical_volume"),
                        speech_enabled=body.get("speech_enabled"),
                        speech_cooldown_ms=body.get("speech_cooldown_ms"),
                        speech_voice=body.get("speech_voice"),
                        update_speech_voice=("speech_voice" in body),
                    )
                    self._send_json(HTTPStatus.OK, updated_audio)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/audio/mute":
                unknown_keys = sorted(set(body.keys()) - {"muted"})
                if unknown_keys:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": f"Unsupported field(s): {', '.join(unknown_keys)}"},
                    )
                    return
                target_muted = True if "muted" not in body else body["muted"]
                try:
                    updated_audio = service.set_audio_muted(target_muted)
                    self._send_json(HTTPStatus.OK, updated_audio)
                except ValueError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            if path == "/api/audio/unmute":
                if body:
                    self._send_json(
                        HTTPStatus.BAD_REQUEST,
                        {"error": "Unsupported request body field(s) for /api/audio/unmute."},
                    )
                    return
                updated_audio = service.set_audio_muted(False)
                self._send_json(HTTPStatus.OK, updated_audio)
                return

            if path == "/api/cameras/probe":
                try:
                    cameras = service.probe_cameras()
                    self._send_json(HTTPStatus.OK, {"available_cameras": cameras})
                except MonitoringStateError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown route: {path}"})

    return DashboardRequestHandler


class SleepWatchDashboardServer:
    """Managed local HTTP dashboard server with clean startup and resource teardown."""

    def __init__(
        self,
        service: MonitoringService | None = None,
        host: str = "127.0.0.1",
        port: int = 8050,
        web_dir: Path = WEB_DIR,
    ) -> None:
        self.service = service or MonitoringService()
        self.host = host
        self.port = int(port)
        self.web_dir = Path(web_dir)
        self._shutdown_event = threading.Event()

        handler_cls = _make_handler_class(
            self.service,
            self.web_dir,
            shutdown_event=self._shutdown_event,
        )
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler_cls)
        self._httpd.daemon_threads = True
        self._thread: threading.Thread | None = None

    @property
    def bound_port(self) -> int:
        return int(self._httpd.server_address[1])

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.bound_port}"

    def start_background(self) -> str:
        """Start the HTTP server in a background daemon thread and return its URL."""
        if self._thread is None or not self._thread.is_alive():
            self._thread = threading.Thread(
                target=self._httpd.serve_forever,
                name="SleepWatchDashboardHTTP",
                daemon=True,
            )
            self._thread.start()
        return self.url

    def serve_forever(self) -> None:
        """Run the HTTP server in the foreground until interrupted."""
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        """Stop monitoring, close camera/MediaPipe resources, and stop the HTTP server."""
        self._shutdown_event.set()
        try:
            self.service.shutdown()
        finally:
            self._httpd.shutdown()
            self._httpd.server_close()
            if self._thread is not None:
                self._thread.join(timeout=2.0)

    def __enter__(self) -> SleepWatchDashboardServer:
        self.start_background()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.shutdown()
