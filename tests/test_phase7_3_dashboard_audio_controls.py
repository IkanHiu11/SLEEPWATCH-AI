"""Automated tests for Phase 7.3 Dashboard Audio Controls, REST APIs, and JS UI."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import io
import json
from pathlib import Path
import shutil
import subprocess
import threading
import time
from typing import Any

import numpy as np
import pytest

from sleepwatch.audio import AlertSoundType, AlertState, DEFAULT_SPEECH_UNAVAILABLE_REASON, UnavailableSpeechAnnouncer
from sleepwatch.calibration import CalibrationBaseline, save_calibration
from sleepwatch.config import (
    AudioConfig,
    CALIBRATION_SCHEMA_VERSION,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_EAR_INDICES,
    SleepWatchConfig,
    TemporalConfig,
)
from sleepwatch.dashboard import MonitoringService, SessionStore, SleepWatchDashboardServer
from sleepwatch.dashboard.server import WEB_DIR, _make_handler_class
from sleepwatch.face_landmarker import DetectedFace, FaceLandmarkerOutput, LandmarkPoint
from sleepwatch.video_io import VideoFrame


class _MockAudioBackend:
    """In-memory audio backend for HTTP/UI tests (no physical speaker dependency)."""

    def __init__(self, *, device_available: bool = True, raise_on_play: Exception | None = None) -> None:
        self.device_available = device_available
        self.raise_on_play = raise_on_play
        self.lock = threading.Lock()
        self.events: list[tuple[str, AlertSoundType | None, float | None]] = []
        self.closed = False

    def is_device_available(self) -> bool:
        return self.device_available

    def play_wav(self, wav_bytes: bytes, sound_type: AlertSoundType, volume: float) -> None:
        del wav_bytes
        with self.lock:
            self.events.append(("play", sound_type, volume))
        if self.raise_on_play is not None:
            raise self.raise_on_play

    def stop(self) -> None:
        with self.lock:
            self.events.append(("stop", None, None))

    def close(self) -> None:
        with self.lock:
            self.closed = True
            self.events.append(("close", None, None))

    def play_calls(self) -> list[tuple[AlertSoundType, float]]:
        with self.lock:
            return [(st, float(vol)) for kind, st, vol in self.events if kind == "play" and st is not None]

    def stop_count(self) -> int:
        with self.lock:
            return sum(1 for kind, *_ in self.events if kind == "stop")


class _InProcessSocket:
    def __init__(self, raw_request: bytes) -> None:
        self._in = io.BytesIO(raw_request)
        self.out = io.BytesIO()

    def makefile(self, mode: str, *_args: Any, **_kwargs: Any) -> Any:
        return self._in if "r" in mode else self.out

    def sendall(self, data: bytes) -> None:
        self.out.write(data)

    def setsockopt(self, *_args: Any, **_kwargs: Any) -> None:
        return None

    def close(self) -> None:
        return None


def _dispatch_http(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | str | None = None,
) -> tuple[int, dict[str, str], bytes]:
    if isinstance(payload, str):
        body_bytes = payload.encode("utf-8")
    elif payload is not None:
        body_bytes = json.dumps(payload).encode("utf-8")
    else:
        body_bytes = b""

    lines = [f"{method} {path} HTTP/1.1", "Host: 127.0.0.1", "Connection: close"]
    if payload is not None:
        lines.extend(["Content-Type: application/json", f"Content-Length: {len(body_bytes)}"])
    raw_req = ("\r\n".join(lines) + "\r\n\r\n").encode("utf-8") + body_bytes
    sock = _InProcessSocket(raw_req)
    handler_cls(sock, ("127.0.0.1", 50000), object())
    head_raw, body = sock.out.getvalue().split(b"\r\n\r\n", 1)
    head_lines = head_raw.decode("latin-1").split("\r\n")
    status = int(head_lines[0].split(" ", 2)[1])
    headers: dict[str, str] = {}
    for line in head_lines[1:]:
        if ":" in line:
            k, v = line.split(":", 1)
            headers[k.strip().lower()] = v.strip()
    return status, headers, body


def _dispatch_json(
    handler_cls: type[Any],
    method: str,
    path: str,
    payload: dict[str, Any] | str | None = None,
) -> tuple[int, dict[str, Any]]:
    code, _hdrs, body = _dispatch_http(handler_cls, method, path, payload=payload)
    return code, json.loads(body.decode("utf-8"))


def _make_landmarks(*, closed: bool) -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.50, y=0.50, z=0.0) for _ in range(478)]

    def set_pt(idx: int, x: float, y: float, z: float = 0.0) -> None:
        pts[idx] = LandmarkPoint(x=x, y=y, z=z)

    set_pt(1, 0.50, 0.52, -0.04)
    set_pt(152, 0.50, 0.72, 0.01)

    dy = 0.002 if closed else 0.014
    for idx, (px, py) in zip(
        RIGHT_EYE_EAR_INDICES,
        [(0.40, 0.42), (0.42, 0.42 - dy), (0.44, 0.42 - dy), (0.46, 0.42), (0.44, 0.42 + dy), (0.42, 0.42 + dy)],
    ):
        set_pt(idx, px, py)
    for idx, (px, py) in zip(
        LEFT_EYE_EAR_INDICES,
        [(0.54, 0.42), (0.56, 0.42 - dy), (0.58, 0.42 - dy), (0.60, 0.42), (0.58, 0.42 + dy), (0.56, 0.42 + dy)],
    ):
        set_pt(idx, px, py)

    set_pt(HEAD_POSE_LANDMARK_INDICES[2], 0.40, 0.42, 0.02)
    set_pt(HEAD_POSE_LANDMARK_INDICES[3], 0.60, 0.42, 0.02)

    set_pt(MOUTH_HORIZONTAL_INDICES[0], 0.44, 0.60, 0.02)
    set_pt(MOUTH_HORIZONTAL_INDICES[1], 0.56, 0.60, 0.02)
    for (up_idx, lo_idx), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        set_pt(up_idx, px, 0.60 - 0.004)
        set_pt(lo_idx, px, 0.60 + 0.004)
    return pts


class _ContinuousScriptedVideo:
    def __init__(self, tags: list[tuple[int, str]], *, step_ms: int = 200, step_delay_s: float = 0.015) -> None:
        self.tags = tags
        self.step_ms = step_ms
        self.step_delay_s = step_delay_s
        self.idx = 0
        self.open_count = 0
        self.opened = False
        self.closed = False

    def open(self) -> None:
        self.open_count += 1
        self.opened = True

    def read(self) -> VideoFrame | None:
        if not self.opened:
            return None
        time.sleep(self.step_delay_s)
        ts_ms = self.idx * self.step_ms
        if self.idx < len(self.tags):
            tag = self.tags[self.idx][1]
        else:
            tag = self.tags[-1][1]
        bgr = np.full((240, 320, 3), 32, dtype=np.uint8)
        bgr[0, 0, 0] = 2 if tag == "CLOSED" else 1
        frame = VideoFrame(
            bgr_frame=bgr,
            rgb_frame=bgr[:, :, ::-1].copy(),
            timestamp_ms=ts_ms,
            frame_index=self.idx,
            width=320,
            height=240,
        )
        self.idx += 1
        return frame

    def close(self) -> None:
        self.opened = False
        self.closed = True


class _SimpleLandmarker:
    def __init__(self) -> None:
        self._open_lm = _make_landmarks(closed=False)
        self._closed_lm = _make_landmarks(closed=True)

    def detect_video(self, rgb_frame: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
        closed = int(rgb_frame[0, 0, 2]) == 2
        return FaceLandmarkerOutput(
            timestamp_ms=timestamp_ms,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=self._closed_lm if closed else self._open_lm, blendshapes={})],
        )

    def close(self) -> None:
        return None


def _fast_temporal_cfg() -> TemporalConfig:
    return TemporalConfig(
        window_duration_ms=4_000,
        min_valid_observation_ms=600,
        prolonged_closure_duration_ms=600,
        possible_sleep_closure_ms=1_000,
        perclos_slightly_drowsy_pct=15.0,
        perclos_highly_drowsy_pct=30.0,
        escalation_persistence_ms=0,
        recovery_persistence_ms=0,
        possible_sleep_persistence_ms=0,
        max_face_absent_ms=500,
        max_frame_gap_ms=1_000,
    )


def _baseline(ear: float = 0.40) -> CalibrationBaseline:
    return CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-12-06T00:00:00+00:00",
        sample_count=40,
        duration_seconds=5.0,
        ear=ear,
        mar=0.01,
        pitch=-5.0,
        yaw=0.0,
        roll=0.0,
    )


def _make_dashboard_service(
    tmp_path: Path,
    *,
    backend: _MockAudioBackend,
    audio_cfg: AudioConfig | None = None,
    schedule: list[tuple[int, str]] | None = None,
    speech_announcer: Any = None,
) -> tuple[MonitoringService, list[_ContinuousScriptedVideo]]:
    calib = tmp_path / "calib.json"
    save_calibration(_baseline(), calib)
    videos: list[_ContinuousScriptedVideo] = []
    tags = schedule or ([(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 4_000, 200)])

    def v_factory(_idx: int) -> _ContinuousScriptedVideo:
        v = _ContinuousScriptedVideo(tags, step_ms=200, step_delay_s=0.015)
        videos.append(v)
        return v

    svc = MonitoringService(
        config=SleepWatchConfig(temporal=_fast_temporal_cfg(), audio=audio_cfg or AudioConfig()),
        session_store=SessionStore(tmp_path / "sessions"),
        calibration_path=calib,
        ml_models_dir=tmp_path / "no_ml",
        video_factory=v_factory,
        landmarker_factory=lambda _cfg: _SimpleLandmarker(),
        audio_backend=backend,
        speech_announcer=speech_announcer,
    )
    return svc, videos


def _wait_until(predicate: Any, timeout_s: float = 4.0) -> bool:
    deadline = time.time() + timeout_s
    while time.time() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return False


def test_audio_status_api_defaults_device_and_speech_unavailable_and_path_privacy(tmp_path: Path) -> None:
    backend = _MockAudioBackend(device_available=False)
    svc, _ = _make_dashboard_service(
        tmp_path,
        backend=backend,
        speech_announcer=UnavailableSpeechAnnouncer(),
    )
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)

        code, audio = _dispatch_json(handler_cls, "GET", "/api/audio")
        assert code == 200
        assert audio["audio_enabled"] is False
        assert audio["muted"] is False
        assert audio["alert_state"] == AlertState.SILENT.value
        assert audio["warning_volume"] == pytest.approx(0.6)
        assert audio["critical_volume"] == pytest.approx(0.9)
        assert audio["warning_volume_pct"] == 60
        assert audio["critical_volume_pct"] == 90
        assert audio["device_available"] is False
        assert "unavailable" in audio["device_status_message"].lower()
        assert audio["speech_enabled"] is False
        assert audio["speech_available"] is False
        assert DEFAULT_SPEECH_UNAVAILABLE_REASON in audio["speech_status_message"]

        # State and settings snapshots include synced audio payload cleanly, and ML stays disabled
        _, state = _dispatch_json(handler_cls, "GET", "/api/state")
        assert state["ml_enabled"] is False
        assert state["audio"]["alert_state"] == AlertState.SILENT.value
        _, settings = _dispatch_json(handler_cls, "GET", "/api/settings")
        assert settings["audio"]["audio_enabled"] is False

        # Trigger internal path-bearing exception and confirm path sanitization strips paths
        backend.device_available = True
        backend.raise_on_play = RuntimeError(r"Cannot open C:\Users\demo\AppData\Local\Temp\secret.wav")
        svc.update_audio_settings(audio_enabled=True)
        svc.alert_manager.update("POSSIBLE_SLEEP", timestamp_ms=5_000, camera_connected=True)
        assert svc.alert_manager.engine.wait_idle(timeout_sec=1.0)
        _, audio_after = _dispatch_json(handler_cls, "GET", "/api/audio")
        assert audio_after["degraded"] is True
        err_text = str(audio_after["audio_error"] or "")
        assert "Users\\demo" not in err_text
        assert "secret.wav" not in err_text
        assert "[path]" in err_text
    finally:
        svc.shutdown()


def test_audio_api_enable_disable_mute_unmute_volume_and_invalid_inputs(tmp_path: Path) -> None:
    backend = _MockAudioBackend(device_available=True)
    svc, _ = _make_dashboard_service(tmp_path, backend=backend)
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)

        # Valid volume updates & enable/disable toggle
        code, res = _dispatch_json(
            handler_cls,
            "POST",
            "/api/audio/settings",
            payload={"audio_enabled": True, "warning_volume": 0.42, "critical_volume": 0.88},
        )
        assert code == 200
        assert res["audio_enabled"] is True
        assert res["warning_volume"] == pytest.approx(0.42)
        assert res["warning_volume_pct"] == 42
        assert res["critical_volume"] == pytest.approx(0.88)
        assert res["critical_volume_pct"] == 88

        # Mute & unmute endpoints
        code, m_res = _dispatch_json(handler_cls, "POST", "/api/audio/mute", payload={})
        assert code == 200 and m_res["muted"] is True and m_res["alert_state"] == "MUTED"

        code, u_res = _dispatch_json(handler_cls, "POST", "/api/audio/unmute", payload={})
        assert code == 200 and u_res["muted"] is False and u_res["alert_state"] == "SILENT"

        # Invalid & out-of-range inputs -> 400 Bad Request without mutating valid values
        bad_payloads: list[dict[str, Any] | str] = [
            {},
            {"warning_volume": -0.05},
            {"warning_volume": 1.25},
            {"critical_volume": 100},
            {"warning_volume": True},
            {"critical_volume": None},
            {"audio_enabled": "yes"},
            {"audio_enabled": 1},
            {"muted": "true"},
            {"ear_close_ratio": 0.5},  # Forbidden threshold modification
            {"thresholds": {"min_ear": 0.1}},
            "{not_valid_json",
        ]
        for bad in bad_payloads:
            bad_code, _ = _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload=bad)
            assert bad_code == 400

        bad_mute_code, _ = _dispatch_json(handler_cls, "POST", "/api/audio/mute", payload={"muted": "no"})
        assert bad_mute_code == 400
        bad_unmute_code, _ = _dispatch_json(handler_cls, "POST", "/api/audio/unmute", payload={"extra": 1})
        assert bad_unmute_code == 400

        # Previously validated state remains intact
        _, check = _dispatch_json(handler_cls, "GET", "/api/audio")
        assert check["warning_volume"] == pytest.approx(0.42)
        assert check["critical_volume"] == pytest.approx(0.88)
        assert check["audio_enabled"] is True
    finally:
        svc.shutdown()


def test_live_audio_controls_disable_mute_unmute_without_restarting_monitoring(tmp_path: Path) -> None:
    backend = _MockAudioBackend(device_available=True)
    # Run long enough for POSSIBLE_SLEEP -> CRITICAL alarm to stay active live
    schedule = [(t, "OPEN") for t in range(0, 1_000, 200)] + [(t, "CLOSED") for t in range(1_000, 10_000, 200)]
    audio_cfg = AudioConfig(
        audio_enabled=False,
        warning_cooldown_ms=100,
        critical_cooldown_ms=1_200,
        critical_repeat_interval_ms=1_500,
    )
    svc, videos = _make_dashboard_service(tmp_path, backend=backend, audio_cfg=audio_cfg, schedule=schedule)
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)
        code, start_res = _dispatch_json(handler_cls, "POST", "/api/monitoring/start", payload={"camera_index": 0})
        assert code == 200
        sid = start_res["session_id"]

        # Enable audio & adjust volumes LIVE during active monitoring without camera restart
        c_en, res_en = _dispatch_json(
            handler_cls,
            "POST",
            "/api/audio/settings",
            payload={"audio_enabled": True, "warning_volume": 0.3, "critical_volume": 0.77},
        )
        assert c_en == 200 and res_en["audio_enabled"] is True
        assert len(videos) == 1 and videos[0].open_count == 1
        assert svc.get_state_snapshot()["active_session_id"] == sid

        # Wait until POSSIBLE_SLEEP triggers live CRITICAL alarm at updated volume 0.77
        assert _wait_until(lambda: any(s == AlertSoundType.CRITICAL for s, _ in backend.play_calls()), timeout_s=4.0)
        crit_vols = [v for s, v in backend.play_calls() if s == AlertSoundType.CRITICAL]
        assert crit_vols[-1] == pytest.approx(0.77)

        # Mute LIVE -> alert_state == MUTED while underlying detection_state remains POSSIBLE_SLEEP
        stops_before_mute = backend.stop_count()
        c_mute, res_mute = _dispatch_json(handler_cls, "POST", "/api/audio/mute", payload={})
        assert c_mute == 200
        assert res_mute["alert_state"] == "MUTED"
        assert res_mute["detection_state"] in {"HIGHLY_DROWSY", "POSSIBLE_SLEEP"}
        assert backend.stop_count() > stops_before_mute

        # Unmute immediately (< 1200ms cooldown) -> respects cooldown instead of instant duplicate blast
        c_unmute, res_unmute = _dispatch_json(handler_cls, "POST", "/api/audio/unmute", payload={})
        assert c_unmute == 200
        assert res_unmute["muted"] is False
        assert res_unmute["alert_state"] in {"WARNING", "CRITICAL"}

        # Disable audio LIVE -> silences active alarm immediately without restarting camera
        stops_before_disable = backend.stop_count()
        c_dis, res_dis = _dispatch_json(handler_cls, "POST", "/api/audio/settings", payload={"audio_enabled": False})
        assert c_dis == 200 and res_dis["audio_enabled"] is False
        assert backend.stop_count() > stops_before_disable
        assert svc.get_state_snapshot()["active_session_id"] == sid
        assert len(videos) == 1 and videos[0].open_count == 1
    finally:
        svc.shutdown()
        assert svc.get_audio_status()["worker_alive"] is False
        assert [t for t in threading.enumerate() if t.name == "SleepWatchAudioEngine" and t.is_alive()] == []


def test_concurrent_audio_settings_requests_preserve_consistent_state(tmp_path: Path) -> None:
    backend = _MockAudioBackend(device_available=True)
    svc, _ = _make_dashboard_service(tmp_path, backend=backend)
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)
        svc.start(camera_index=0)

        def _worker(idx: int) -> int:
            warn_v = round(0.2 + (idx % 5) * 0.15, 2)
            crit_v = round(0.4 + (idx % 5) * 0.12, 2)
            c1, _ = _dispatch_json(
                handler_cls,
                "POST",
                "/api/audio/settings",
                payload={"audio_enabled": (idx % 2 == 0), "warning_volume": warn_v, "critical_volume": crit_v},
            )
            c2, _ = _dispatch_json(handler_cls, "POST", "/api/audio/mute", payload={"muted": (idx % 3 == 0)})
            c3, _ = _dispatch_json(handler_cls, "GET", "/api/audio")
            return 200 if (c1 == 200 and c2 == 200 and c3 == 200) else 500

        with ThreadPoolExecutor(max_workers=8) as pool:
            results = list(pool.map(_worker, range(24)))

        assert all(code == 200 for code in results)
        final_audio = svc.get_audio_status()
        assert 0.0 <= final_audio["warning_volume"] <= 1.0
        assert 0.0 <= final_audio["critical_volume"] <= 1.0
        assert final_audio["alert_state"] in {"SILENT", "WARNING", "CRITICAL", "MUTED"}
    finally:
        svc.shutdown()


def test_dashboard_html_css_and_javascript_audio_controls_behavior(tmp_path: Path) -> None:
    svc, _ = _make_dashboard_service(
        tmp_path,
        backend=_MockAudioBackend(device_available=False),
        speech_announcer=UnavailableSpeechAnnouncer(),
    )
    try:
        handler_cls = _make_handler_class(svc, WEB_DIR)
        st_html, _, html_bytes = _dispatch_http(handler_cls, "GET", "/")
        assert st_html == 200
        html = html_bytes.decode("utf-8")

        for expected in (
            "Audio Alert Settings",
            "setAudioEnabled",
            "btnAudioMute",
            "btnQuickMute",
            "setWarningVolume",
            "setCriticalVolume",
            "setAudioAlertState",
            "ovAudioState",
            "audioDeviceNotice",
            "audioSpeechNotice",
            "SILENT",
            "WARNING",
            "CRITICAL",
            "MUTED",
        ):
            assert expected in html

        st_css, _, css_bytes = _dispatch_http(handler_cls, "GET", "/static/styles.css")
        assert st_css == 200
        css = css_bytes.decode("utf-8")
        for cls_name in (".audio-SILENT", ".audio-WARNING", ".audio-CRITICAL", ".audio-MUTED", ".range-slider"):
            assert cls_name in css
    finally:
        svc.shutdown()

    node_exe = shutil.which("node")
    if node_exe is None:
        pytest.skip("Node.js unavailable for JS runtime DOM check")

    app_js_path = (WEB_DIR / "app.js").resolve()
    node_script = f"""
const fs = require("fs");
const vm = require("vm");

const elements = new Map();
function makeEl(id) {{
  if (elements.has(id)) return elements.get(id);
  const el = {{
    id,
    value: "0",
    checked: false,
    disabled: false,
    textContent: "",
    innerHTML: "",
    className: "",
    dataset: {{}},
    attrs: {{}},
    listeners: {{}},
    style: {{}},
    classList: {{
      classes: new Set(),
      add(c) {{ this.classes.add(c); }},
      remove(c) {{ this.classes.delete(c); }},
      toggle(c, force) {{
        if (force === undefined) {{
          if (this.classes.has(c)) this.classes.delete(c); else this.classes.add(c);
        }} else if (force) this.classes.add(c); else this.classes.delete(c);
      }},
      contains(c) {{ return this.classes.has(c); }},
    }},
    setAttribute(k, v) {{ this.attrs[k] = v; }},
    addEventListener(ev, fn) {{
      if (!this.listeners[ev]) this.listeners[ev] = [];
      this.listeners[ev].push(fn);
    }},
    dispatch(ev) {{
      for (const fn of (this.listeners[ev] || [])) fn({{ target: el }});
    }},
    removeAttribute() {{}},
    getContext() {{
      return {{
        clearRect() {{}}, fillRect() {{}}, beginPath() {{}}, moveTo() {{}},
        lineTo() {{}}, stroke() {{}}, fillText() {{}}, setLineDash() {{}},
      }};
    }},
    getBoundingClientRect() {{ return {{ left: 0, width: 100 }}; }},
  }};
  elements.set(id, el);
  return el;
}}

const requiredIds = [
  "alertBanner", "ovMonitoring", "ovCamera", "ovFace", "ovState", "ovTimer", "ovMode", "ovAudioState",
  "liveFps", "liveStateBadge", "liveRuleConf", "liveExplanation", "liveAudioStateBadge", "liveAudioSummary",
  "btnQuickMute", "multiFaceNotice", "experimentalMlRow", "btnStart", "btnStop", "quickCameraIndex",
  "videoStream", "videoPlaceholder", "mAvgEar", "mLrEar", "mMar", "mPerclos", "mBlinks", "mBlinkRate",
  "mBlinkDur", "mProlonged", "mYawns", "mNods", "mPose", "mObsQuality", "liveTrendCanvas", "liveAlertList",
  "btnRefreshHistory", "btnProbeCameras", "probeResult", "btnSaveSettings", "setCameraIndex", "setMlEnabled",
  "setMlModel", "setMlStatus", "setSessionsDir", "calibCardBody", "thresholdsLockedNote", "settingsFeedback",
  "chartTimeline", "setAudioEnabled", "setAudioEnabledLabel", "btnAudioMute", "setAudioMuteState",
  "setAudioAlertState", "setWarningVolume", "valWarningVolume", "setCriticalVolume", "valCriticalVolume",
  "audioDeviceNotice", "audioDeviceStatusText", "audioSpeechNotice", "audioSpeechStatusText", "audioFeedback",
  "corruptedSessionsNotice", "historyList"
];
requiredIds.forEach(makeEl);

const fetchCalls = [];
let mockAudio = {{
  audio_enabled: false,
  muted: false,
  alert_state: "SILENT",
  detection_state: "UNKNOWN",
  device_available: false,
  device_status_message: "Audio output device unavailable — visual alerts continue normally.",
  degraded: false,
  warning_volume: 0.6,
  critical_volume: 0.9,
  warning_volume_pct: 60,
  critical_volume_pct: 90,
  speech_available: false,
  speech_status_message: "No offline text-to-speech engine is installed in the current environment; spoken announcements remain unavailable in Phase 7.2.",
}};

const sandbox = {{
  document: {{
    getElementById: (id) => makeEl(id),
    querySelectorAll: () => [],
    querySelector: () => null,
    createElement: () => makeEl("tmp"),
    body: {{ appendChild() {{}} }},
  }},
  fetch: async (url, opts = {{}}) => {{
    fetchCalls.push({{ url, method: opts.method || "GET", body: opts.body || null }});
    if (url === "/api/settings") {{
      return {{ ok: true, json: async () => ({{ camera_index: 0, sessions_dir: "sessions", ml_available: false, available_ml_models: [], ml_enabled: false, ml_status_message: "Unavailable", calibration: {{ loaded: false, message: "None" }}, thresholds_locked_notice: "Locked", audio: mockAudio }}) }};
    }}
    if (url === "/api/sessions") {{
      return {{ ok: true, json: async () => ({{ sessions: [], corrupted_sessions: [] }}) }};
    }}
    if (url === "/api/state") {{
      return {{ ok: true, json: async () => ({{ status: "IDLE", camera_connected: false, camera_index: 0, inference_mode: "RULE_BASED", metrics: {{ alertness_state: "UNKNOWN" }}, audio: mockAudio }}) }};
    }}
    if (url === "/api/audio/settings") {{
      const p = JSON.parse(opts.body);
      if (p.audio_enabled !== undefined) mockAudio.audio_enabled = p.audio_enabled;
      if (p.warning_volume !== undefined) {{
        mockAudio.warning_volume = p.warning_volume;
        mockAudio.warning_volume_pct = Math.round(p.warning_volume * 100);
      }}
      if (p.critical_volume !== undefined) {{
        mockAudio.critical_volume = p.critical_volume;
        mockAudio.critical_volume_pct = Math.round(p.critical_volume * 100);
      }}
      mockAudio.alert_state = mockAudio.muted ? "MUTED" : (mockAudio.audio_enabled ? "WARNING" : "SILENT");
      return {{ ok: true, json: async () => mockAudio }};
    }}
    if (url === "/api/audio/mute") {{
      mockAudio.muted = true;
      mockAudio.alert_state = "MUTED";
      return {{ ok: true, json: async () => mockAudio }};
    }}
    if (url === "/api/audio/unmute") {{
      mockAudio.muted = false;
      mockAudio.alert_state = "SILENT";
      return {{ ok: true, json: async () => mockAudio }};
    }}
    return {{ ok: false, status: 404, json: async () => ({{ error: "Not found" }}) }};
  }},
  setInterval: () => 1,
  Number, Boolean, Math, JSON, Date, encodeURIComponent,
}};

vm.runInNewContext(fs.readFileSync({json.dumps(str(app_js_path))}, "utf8"), sandbox);

(async () => {{
  await new Promise((r) => setTimeout(r, 30));
  const warnNotice = makeEl("audioDeviceNotice");
  if (!warnNotice.classList.contains("audio-status-warn")) throw new Error("Expected audioDeviceNotice warning class");
  if (!makeEl("audioSpeechStatusText").textContent.includes("No offline text-to-speech")) throw new Error("Missing speech unavailable notice");

  makeEl("setAudioEnabled").checked = true;
  makeEl("setAudioEnabled").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  makeEl("setWarningVolume").value = "75";
  makeEl("setWarningVolume").dispatch("input");
  if (makeEl("valWarningVolume").textContent !== "75%") throw new Error("Warning slider label failed");
  makeEl("setWarningVolume").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  makeEl("setCriticalVolume").value = "82";
  makeEl("setCriticalVolume").dispatch("input");
  if (makeEl("valCriticalVolume").textContent !== "82%") throw new Error("Critical slider label failed");
  makeEl("setCriticalVolume").dispatch("change");
  await new Promise((r) => setTimeout(r, 20));

  makeEl("btnAudioMute").dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  if (makeEl("setAudioAlertState").textContent !== "MUTED") throw new Error("Expected MUTED badge after mute click");

  makeEl("btnQuickMute").dispatch("click");
  await new Promise((r) => setTimeout(r, 20));
  if (makeEl("setAudioAlertState").textContent !== "SILENT") throw new Error("Expected SILENT badge after unmute click");

  console.log(JSON.stringify({{ calls: fetchCalls.map((c) => [c.method, c.url, c.body]) }}));
}})().catch((err) => {{
  console.error(err);
  process.exit(1);
}});
"""
    proc = subprocess.run(
        [node_exe, "-e", node_script],
        capture_output=True,
        text=True,
        check=True,
        timeout=15,
    )
    js_result = json.loads(proc.stdout)
    called_urls = [(m, u) for m, u, _ in js_result["calls"]]
    assert ("POST", "/api/audio/settings") in called_urls
    assert ("POST", "/api/audio/mute") in called_urls
    assert ("POST", "/api/audio/unmute") in called_urls
    assert any(
        u == "/api/audio/settings" and b is not None and json.loads(b).get("critical_volume") == 0.82
        for _m, u, b in js_result["calls"]
    )
