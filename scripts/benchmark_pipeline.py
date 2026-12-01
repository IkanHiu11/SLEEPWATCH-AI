"""Reproducible performance & stability benchmark for SLEEPWATCH AI (Phase 6)."""

from __future__ import annotations

import ctypes
from ctypes import wintypes
import io
import json
from pathlib import Path
import sys
import tempfile
import threading
import time
from typing import Any

import cv2
import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
SRC_DIR = PROJECT_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.config import (
    CALIBRATION_SCHEMA_VERSION,
    DEFAULT_FACE_LANDMARKER_MODEL,
    FaceLandmarkerConfig,
    HEAD_POSE_LANDMARK_INDICES,
    LEFT_EYE_EAR_INDICES,
    MOUTH_HORIZONTAL_INDICES,
    MOUTH_VERTICAL_PAIRS,
    RIGHT_EYE_EAR_INDICES,
    SleepWatchConfig,
)
from sleepwatch.dashboard import MonitoringService, SessionRecorder, SessionStore
from sleepwatch.dashboard.server import WEB_DIR, _make_handler_class
from sleepwatch.face_landmarker import (
    DetectedFace,
    FaceLandmarkerOutput,
    FaceLandmarkerWrapper,
    LandmarkPoint,
    draw_face_landmarks,
)
from sleepwatch.features import FeatureExtractor
from sleepwatch.temporal import TemporalAnalysisPipeline
from sleepwatch.video_io import VideoFrame, bgr_to_rgb


class _PROCESS_MEMORY_COUNTERS(ctypes.Structure):
    _fields_ = [
        ("cb", wintypes.DWORD),
        ("PageFaultCount", wintypes.DWORD),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


def _get_rss_mb() -> float:
    kernel32 = ctypes.windll.kernel32
    psapi = ctypes.windll.psapi
    kernel32.GetCurrentProcess.restype = wintypes.HANDLE
    psapi.GetProcessMemoryInfo.argtypes = [
        wintypes.HANDLE,
        ctypes.POINTER(_PROCESS_MEMORY_COUNTERS),
        wintypes.DWORD,
    ]
    psapi.GetProcessMemoryInfo.restype = wintypes.BOOL
    counters = _PROCESS_MEMORY_COUNTERS()
    counters.cb = ctypes.sizeof(_PROCESS_MEMORY_COUNTERS)
    handle = kernel32.GetCurrentProcess()
    if not psapi.GetProcessMemoryInfo(handle, ctypes.byref(counters), counters.cb):
        raise ctypes.WinError()
    return counters.WorkingSetSize / (1024 * 1024)


def _make_landmarks() -> list[LandmarkPoint]:
    pts = [LandmarkPoint(x=0.5, y=0.5, z=0.0) for _ in range(478)]

    def sp(i: int, x: float, y: float, z: float = 0.0) -> None:
        pts[i] = LandmarkPoint(x=x, y=y, z=z)

    sp(1, 0.50, 0.52, -0.04)
    sp(152, 0.50, 0.72, 0.01)
    dy = 0.012
    for idx, (x, y) in zip(
        RIGHT_EYE_EAR_INDICES,
        [(0.40, 0.42), (0.42, 0.42 - dy), (0.44, 0.42 - dy), (0.46, 0.42), (0.44, 0.42 + dy), (0.42, 0.42 + dy)],
    ):
        sp(idx, x, y)
    for idx, (x, y) in zip(
        LEFT_EYE_EAR_INDICES,
        [(0.54, 0.42), (0.56, 0.42 - dy), (0.58, 0.42 - dy), (0.60, 0.42), (0.58, 0.42 + dy), (0.56, 0.42 + dy)],
    ):
        sp(idx, x, y)
    sp(HEAD_POSE_LANDMARK_INDICES[2], 0.40, 0.42, 0.02)
    sp(HEAD_POSE_LANDMARK_INDICES[3], 0.60, 0.42, 0.02)
    sp(MOUTH_HORIZONTAL_INDICES[0], 0.44, 0.60, 0.02)
    sp(MOUTH_HORIZONTAL_INDICES[1], 0.56, 0.60, 0.02)
    for (u, lo), px in zip(MOUTH_VERTICAL_PAIRS, [0.48, 0.50, 0.52]):
        sp(u, px, 0.595)
        sp(lo, px, 0.605)
    return pts


class _BenchmarkHttpSocket:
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


def benchmark_mediapipe_stage(n_frames: int = 120) -> dict[str, Any]:
    frame_bgr = np.full((480, 640, 3), 64, dtype=np.uint8)
    cv2.ellipse(frame_bgr, (320, 240), (110, 140), 0, 0, 360, (190, 160, 140), -1)

    t0 = time.perf_counter()
    with FaceLandmarkerWrapper(FaceLandmarkerConfig(model_path=DEFAULT_FACE_LANDMARKER_MODEL)) as lm:
        init_ms = (time.perf_counter() - t0) * 1000.0
        rgb_times: list[float] = []
        mp_times: list[float] = []
        draw_times: list[float] = []
        jpeg_times: list[float] = []

        fake_det = FaceLandmarkerOutput(
            timestamp_ms=0,
            face_detected=True,
            num_faces=1,
            faces=[DetectedFace(landmarks=_make_landmarks(), blendshapes={})],
        )

        rss_before = _get_rss_mb()
        cpu_start = time.process_time()
        wall_start = time.perf_counter()

        for i in range(n_frames):
            ts = i * 33
            a = time.perf_counter()
            rgb = bgr_to_rgb(frame_bgr)
            b = time.perf_counter()
            _ = lm.detect_video(rgb, ts)
            c = time.perf_counter()
            ann = draw_face_landmarks(
                frame_bgr,
                fake_det,
                draw_tesselation=False,
                draw_contours=True,
                draw_irises=True,
            )
            d = time.perf_counter()
            ok, buf = cv2.imencode(".jpg", ann, [int(cv2.IMWRITE_JPEG_QUALITY), 80])
            e = time.perf_counter()
            assert ok and len(buf) > 0
            rgb_times.append((b - a) * 1000.0)
            mp_times.append((c - b) * 1000.0)
            draw_times.append((d - c) * 1000.0)
            jpeg_times.append((e - d) * 1000.0)

        wall_elapsed = time.perf_counter() - wall_start
        cpu_elapsed = time.process_time() - cpu_start
        rss_after = _get_rss_mb()

    return {
        "frames": n_frames,
        "mediapipe_init_ms": round(init_ms, 2),
        "avg_bgr_to_rgb_ms": round(float(np.mean(rgb_times)), 3),
        "avg_mediapipe_detect_ms": round(float(np.mean(mp_times)), 3),
        "p95_mediapipe_detect_ms": round(float(np.percentile(mp_times, 95)), 3),
        "avg_draw_landmarks_ms": round(float(np.mean(draw_times)), 3),
        "avg_jpeg_encode_ms": round(float(np.mean(jpeg_times)), 3),
        "effective_max_fps": round(n_frames / wall_elapsed, 2),
        "cpu_time_pct_single_core": round((cpu_elapsed / wall_elapsed) * 100.0, 1),
        "rss_before_mb": round(rss_before, 2),
        "rss_after_mb": round(rss_after, 2),
    }


def benchmark_extended_pipeline_and_dashboard(n_frames: int = 9_000) -> dict[str, Any]:
    """Simulate an extended ~5-minute (9,000 frames @ 30 FPS) run without dropping real sessions."""
    extractor = FeatureExtractor()
    calib_path = PROJECT_ROOT / "outputs" / "calibration" / "neutral_baseline.json"
    landmarks = _make_landmarks()
    det_faces = [DetectedFace(landmarks=landmarks, blendshapes={})]
    baseline = CalibrationBaseline(
        version=CALIBRATION_SCHEMA_VERSION,
        calibrated_at_utc="2026-11-23T00:00:00+00:00",
        sample_count=50,
        duration_seconds=5.0,
        ear=0.40,
        mar=0.01,
        pitch=-10.0,
        yaw=0.0,
        roll=0.0,
    )
    pipeline = TemporalAnalysisPipeline(baseline=baseline)

    ext_times: list[float] = []
    temp_times: list[float] = []
    rec_times: list[float] = []
    snap_times: list[float] = []
    http_times: list[float] = []
    rss_checkpoints: list[float] = []

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        store = SessionStore(tmp_dir / "sessions")
        service = MonitoringService(
            config=SleepWatchConfig(),
            session_store=store,
            calibration_path=calib_path,
            ml_models_dir=tmp_dir / "no_ml",
        )
        recorder = SessionRecorder(
            session_id="session_benchmark_300s",
            camera_index=0,
            inference_mode="RULE_BASED",
            ml_model_name=None,
            calibrated=True,
        )

        cpu_start = time.process_time()
        wall_start = time.perf_counter()
        rss_start = _get_rss_mb()

        for i in range(n_frames):
            ts = i * 33
            cur_det = FaceLandmarkerOutput(timestamp_ms=ts, face_detected=True, num_faces=1, faces=det_faces)
            a = time.perf_counter()
            feats = extractor.extract(cur_det, 640, 480)
            b = time.perf_counter()
            res = pipeline.process(feats)
            c = time.perf_counter()
            recorder.record(res)
            d = time.perf_counter()
            ext_times.append((b - a) * 1000.0)
            temp_times.append((c - b) * 1000.0)
            rec_times.append((d - c) * 1000.0)
            if i % 1500 == 0:
                rss_checkpoints.append(round(_get_rss_mb(), 2))

        wall_elapsed = time.perf_counter() - wall_start
        cpu_elapsed = time.process_time() - cpu_start
        rss_end = _get_rss_mb()

        summary, rows = recorder.finalize(stop_reason="benchmark_complete")
        saved_dir = store.save_session(summary, rows)
        sum_bytes = (saved_dir / "summary.json").stat().st_size
        csv_bytes = (saved_dir / "timeline.csv").stat().st_size

        # Snapshot + HTTP /api/state handler latency check
        for _ in range(500):
            s0 = time.perf_counter()
            _ = service.get_state_snapshot()
            snap_times.append((time.perf_counter() - s0) * 1000.0)

        handler_cls = _make_handler_class(service, WEB_DIR)
        raw_get = b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"
        for _ in range(200):
            h0 = time.perf_counter()
            sock = _BenchmarkHttpSocket(raw_get)
            handler_cls(sock, ("127.0.0.1", 50000), object())
            http_times.append((time.perf_counter() - h0) * 1000.0)

    simulated_min = (n_frames * 33) / 60_000.0
    return {
        "simulated_frames": n_frames,
        "simulated_duration_sec": round(n_frames * 0.033, 1),
        "wall_compute_sec": round(wall_elapsed, 3),
        "cpu_pct_single_core": round((cpu_elapsed / wall_elapsed) * 100.0, 1),
        "avg_feature_extract_ms": round(float(np.mean(ext_times)), 4),
        "avg_temporal_process_ms": round(float(np.mean(temp_times)), 4),
        "p95_temporal_process_ms": round(float(np.percentile(temp_times, 95)), 4),
        "avg_recorder_record_ms": round(float(np.mean(rec_times)), 4),
        "avg_snapshot_call_ms": round(float(np.mean(snap_times)), 4),
        "p95_snapshot_call_ms": round(float(np.percentile(snap_times, 95)), 4),
        "avg_http_api_state_ms": round(float(np.mean(http_times)), 4),
        "p95_http_api_state_ms": round(float(np.percentile(http_times, 95)), 4),
        "rss_start_mb": round(rss_start, 2),
        "rss_end_mb": round(rss_end, 2),
        "rss_checkpoints_mb": rss_checkpoints,
        "saved_summary_bytes": sum_bytes,
        "saved_timeline_csv_bytes": csv_bytes,
        "est_storage_kb_per_min": round(((sum_bytes + csv_bytes) / 1024.0) / simulated_min, 2),
    }


def benchmark_paced_concurrent_dashboard(n_frames: int = 90) -> dict[str, Any]:
    """Measure live-paced (~30 FPS) MonitoringService CPU % and concurrent /api/state latency."""
    landmarks = _make_landmarks()

    class _PacedVideo:
        def __init__(self) -> None:
            self.idx = 0
            self.opened = False
            self._bgr = np.full((480, 640, 3), 40, dtype=np.uint8)
            self._rgb = self._bgr[:, :, ::-1].copy()

        def open(self) -> None:
            self.opened = True

        def read(self) -> VideoFrame | None:
            if not self.opened or self.idx >= n_frames:
                return None
            time.sleep(0.033)
            vf = VideoFrame(
                bgr_frame=self._bgr,
                rgb_frame=self._rgb,
                timestamp_ms=self.idx * 33,
                frame_index=self.idx,
                width=640,
                height=480,
            )
            self.idx += 1
            return vf

        def close(self) -> None:
            self.opened = False

    class _FastLandmarker:
        def detect_video(self, _rgb: np.ndarray, timestamp_ms: int) -> FaceLandmarkerOutput:
            return FaceLandmarkerOutput(
                timestamp_ms=timestamp_ms,
                face_detected=True,
                num_faces=1,
                faces=[DetectedFace(landmarks=landmarks, blendshapes={})],
            )

        def close(self) -> None:
            return None

    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        calib_path = PROJECT_ROOT / "outputs" / "calibration" / "neutral_baseline.json"
        service = MonitoringService(
            config=SleepWatchConfig(),
            session_store=SessionStore(tmp_dir / "sessions"),
            calibration_path=calib_path,
            ml_models_dir=tmp_dir / "no_ml",
            video_factory=lambda _idx: _PacedVideo(),
            landmarker_factory=lambda _cfg: _FastLandmarker(),
        )
        handler_cls = _make_handler_class(service, WEB_DIR)
        raw_get = b"GET /api/state HTTP/1.1\r\nHost: 127.0.0.1\r\nConnection: close\r\n\r\n"

        poll_latencies_ms: list[float] = []
        cpu_start = time.process_time()
        wall_start = time.perf_counter()

        service.start(camera_index=0)
        while service.is_streaming_active():
            t0 = time.perf_counter()
            sock = _BenchmarkHttpSocket(raw_get)
            handler_cls(sock, ("127.0.0.1", 50000), object())
            poll_latencies_ms.append((time.perf_counter() - t0) * 1000.0)
            time.sleep(0.10)

        service.stop()
        wall_elapsed = time.perf_counter() - wall_start
        cpu_elapsed = time.process_time() - cpu_start

    return {
        "frames": n_frames,
        "wall_duration_sec": round(wall_elapsed, 3),
        "observed_avg_fps": round(n_frames / wall_elapsed, 2),
        "paced_cpu_pct_single_core": round((cpu_elapsed / wall_elapsed) * 100.0, 1),
        "concurrent_api_state_polls": len(poll_latencies_ms),
        "avg_concurrent_api_state_ms": round(float(np.mean(poll_latencies_ms)), 4) if poll_latencies_ms else 0.0,
        "p95_concurrent_api_state_ms": round(float(np.percentile(poll_latencies_ms, 95)), 4) if poll_latencies_ms else 0.0,
    }


def main() -> int:
    report = {
        "mediapipe_stage": benchmark_mediapipe_stage(120),
        "extended_pipeline_and_dashboard": benchmark_extended_pipeline_and_dashboard(9_000),
        "paced_concurrent_dashboard": benchmark_paced_concurrent_dashboard(90),
    }
    print(json.dumps(report, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
