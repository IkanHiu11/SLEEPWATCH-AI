"""Isolated local HTTP + MJPEG acquisition UI server for Phase 4.1.9 pilot collection."""

from __future__ import annotations

from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
from pathlib import Path
import threading
import time
from typing import Any
from urllib.parse import parse_qs, urlparse

from scripts.calibration_pilot.analyzer import analyze_pilot_corpus
from scripts.calibration_pilot.capture import (
    PilotAcquisitionError,
    PilotAcquisitionService,
    PilotAcquisitionStateError,
)
from scripts.calibration_pilot.models import (
    CaptureCondition,
    DEFAULT_PILOT_DURATION_SEC,
    DEFAULT_PILOT_MIN_UI_PORT,
    InvalidIdentifierError,
    PilotCaptureConfig,
    PilotPrivacyConfig,
    PilotStage,
    RAW_VIDEO_CONSENT_STATEMENT,
)
from scripts.calibration_pilot.storage import DuplicateIdentifierError

PILOT_WEB_DIR = Path(__file__).resolve().parent / "web"

_CONTENT_TYPES: dict[str, str] = {
    ".html": "text/html; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".js": "application/javascript; charset=utf-8",
    ".json": "application/json; charset=utf-8",
}


def _make_pilot_handler_class(
    service: PilotAcquisitionService,
    web_dir: Path,
    shutdown_event: threading.Event | None = None,
) -> type[BaseHTTPRequestHandler]:
    stop_signal = shutdown_event or threading.Event()

    class PilotRequestHandler(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def log_message(self, format: str, *args: Any) -> None:  # noqa: A003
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
                self._send_json(HTTPStatus.NOT_FOUND, {"error": "Static asset not found."})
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
            query = parse_qs(parsed.query)

            if path == "/":
                self._serve_static("index.html")
                return
            if path.startswith("/static/"):
                self._serve_static(path[len("/static/"):])
                return
            if path == "/api/state":
                snap = service.get_state_snapshot()
                snap["consent_statement"] = RAW_VIDEO_CONSENT_STATEMENT
                self._send_json(HTTPStatus.OK, snap)
                return
            if path == "/api/suggest_ids":
                try:
                    pid = (query.get("participant_id") or [None])[0]
                    sid = (query.get("session_id") or [None])[0]
                    next_pid = service.storage.next_participant_id()
                    resolved_pid = pid or next_pid
                    next_sid = service.storage.next_session_id(resolved_pid)
                    resolved_sid = sid or next_sid
                    next_rid = service.storage.next_recording_id(resolved_pid, resolved_sid)
                    self._send_json(
                        HTTPStatus.OK,
                        {
                            "next_new_participant_id": next_pid,
                            "participant_id": resolved_pid,
                            "next_session_id": next_sid,
                            "session_id": resolved_sid,
                            "next_recording_id": next_rid,
                            "existing_participants": service.storage.list_participant_ids(),
                        },
                    )
                except InvalidIdentifierError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return
            if path == "/api/stream":
                self._serve_mjpeg_stream()
                return
            if path == "/api/recordings":
                valid, corrupted = service.storage.list_recordings_report()
                summary = analyze_pilot_corpus(service.storage.root_dir, reanalyze_recordings=False)
                self._send_json(
                    HTTPStatus.OK,
                    {
                        "recordings": valid,
                        "corrupted_records": corrupted,
                        "corpus_summary": summary,
                    },
                )
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

        def do_POST(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = parsed.path

            try:
                body = self._read_json_body()
            except Exception as exc:
                self._send_json(HTTPStatus.BAD_REQUEST, {"error": f"Invalid JSON request: {exc}"})
                return

            if path == "/api/start":
                try:
                    privacy = PilotPrivacyConfig(
                        record_raw_video=bool(body.get("record_raw_video", False)),
                        consent_confirmed=bool(body.get("consent_confirmed", False)),
                    )
                    config = PilotCaptureConfig(
                        participant_id=str(body.get("participant_id", "")),
                        session_id=str(body.get("session_id", "S001")),
                        recording_id=str(body.get("recording_id", "R001")),
                        camera_setup_id=str(body.get("camera_setup_id", "CAM_DEFAULT_01")),
                        pilot_stage=PilotStage(str(body.get("pilot_stage", PilotStage.STAGE_A_TECHNICAL.value))),
                        capture_condition=CaptureCondition(
                            str(body.get("capture_condition", CaptureCondition.NEUTRAL_NATURAL_BLINK.value))
                        ),
                        camera_position_tag=str(body.get("camera_position_tag", "laptop_low")),
                        lighting_condition=str(body.get("lighting_condition", "even_daylight")),
                        glasses_worn=str(body.get("glasses_worn", "none")),
                        target_duration_sec=float(body.get("target_duration_sec", DEFAULT_PILOT_DURATION_SEC)),
                        camera_index=int(body.get("camera_index", 0)),
                        privacy=privacy,
                        stage_b_review_acknowledged=bool(body.get("stage_b_review_acknowledged", False)),
                        setup_notes=str(body.get("setup_notes", "")),
                    )
                    rec_key = service.start_capture(config)
                    self._send_json(HTTPStatus.OK, {"unique_recording_key": rec_key, "status": "CAPTURING"})
                except DuplicateIdentifierError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except (InvalidIdentifierError, ValueError) as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                except PilotAcquisitionStateError as exc:
                    self._send_json(HTTPStatus.CONFLICT, {"error": str(exc)})
                except PilotAcquisitionError as exc:
                    self._send_json(HTTPStatus.SERVICE_UNAVAILABLE, {"error": str(exc)})
                return

            if path == "/api/stop":
                abort = bool(body.get("abort", False))
                bundle = service.stop_capture(abort=abort)
                self._send_json(HTTPStatus.OK, {"stopped": True, "completed_recording": bundle})
                return

            if path == "/api/analyze":
                reanalyze = bool(body.get("reanalyze_all", True))
                summary = analyze_pilot_corpus(service.storage.root_dir, reanalyze_recordings=reanalyze)
                self._send_json(HTTPStatus.OK, {"corpus_summary": summary})
                return

            if path == "/api/raw_video/delete":
                try:
                    result = service.storage.delete_raw_video(
                        participant_id=str(body.get("participant_id", "")),
                        session_id=str(body.get("session_id", "")),
                        recording_id=str(body.get("recording_id", "")),
                    )
                    summary = analyze_pilot_corpus(service.storage.root_dir, reanalyze_recordings=False)
                    self._send_json(HTTPStatus.OK, {"deleted": result, "corpus_summary": summary})
                except FileNotFoundError as exc:
                    self._send_json(HTTPStatus.NOT_FOUND, {"error": str(exc)})
                except InvalidIdentifierError as exc:
                    self._send_json(HTTPStatus.BAD_REQUEST, {"error": str(exc)})
                return

            self._send_json(HTTPStatus.NOT_FOUND, {"error": f"Unknown endpoint: {path}"})

    return PilotRequestHandler


class PilotAcquisitionServer:
    """Thread-safe lifecycle wrapper around local ThreadingHTTPServer for Pilot UI."""

    def __init__(
        self,
        service: PilotAcquisitionService,
        host: str = "127.0.0.1",
        port: int = DEFAULT_PILOT_MIN_UI_PORT,
        web_dir: Path = PILOT_WEB_DIR,
    ) -> None:
        self.service = service
        self.host = host
        self.port = int(port)
        self.web_dir = Path(web_dir)
        self._shutdown_event = threading.Event()
        handler_cls = _make_pilot_handler_class(
            service=self.service,
            web_dir=self.web_dir,
            shutdown_event=self._shutdown_event,
        )
        self._httpd = ThreadingHTTPServer((self.host, self.port), handler_cls)
        self.port = int(self._httpd.server_address[1])
        self._thread: threading.Thread | None = None

    @property
    def url(self) -> str:
        return f"http://{self.host}:{self.port}"

    def start(self) -> None:
        if self._thread is not None and self._thread.is_alive():
            return
        self._shutdown_event.clear()
        self._thread = threading.Thread(
            target=self._httpd.serve_forever,
            name="SleepWatchPilotHTTP",
            daemon=True,
        )
        self._thread.start()

    def serve_forever(self) -> None:
        self._shutdown_event.clear()
        self._httpd.serve_forever()

    def shutdown(self) -> None:
        self._shutdown_event.set()
        if self.service.is_streaming_active():
            self.service.stop_capture(abort=False)
        self._httpd.shutdown()
        self._httpd.server_close()
        if self._thread is not None and self._thread.is_alive():
            self._thread.join(timeout=3.0)
