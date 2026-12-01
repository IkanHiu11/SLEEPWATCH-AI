"""Temporal feature tracking, event detection, and rolling-window analysis."""

from sleepwatch.temporal.blink_detector import (
    BlinkDetector,
    BlinkDetectorState,
    BlinkEvent,
    ProlongedClosureEvent,
)
from sleepwatch.temporal.head_nod_detector import (
    HeadNodDetector,
    HeadNodDetectorState,
    HeadNodEvent,
)
from sleepwatch.temporal.perclos import PerclosResult, calculate_perclos
from sleepwatch.temporal.pipeline import TemporalAnalysisPipeline, TemporalPipelineResult
from sleepwatch.temporal.temporal_tracker import (
    ObservationStats,
    TemporalTracker,
    TrackedSample,
)
from sleepwatch.temporal.window_analyzer import WindowAnalyzer, WindowSummary
from sleepwatch.temporal.yawn_detector import (
    PossibleYawnEvent,
    YawnDetector,
    YawnDetectorState,
)

__all__ = [
    "BlinkDetector",
    "BlinkDetectorState",
    "BlinkEvent",
    "HeadNodDetector",
    "HeadNodDetectorState",
    "HeadNodEvent",
    "ObservationStats",
    "PerclosResult",
    "PossibleYawnEvent",
    "ProlongedClosureEvent",
    "TemporalAnalysisPipeline",
    "TemporalPipelineResult",
    "TemporalTracker",
    "TrackedSample",
    "WindowAnalyzer",
    "WindowSummary",
    "YawnDetector",
    "YawnDetectorState",
    "calculate_perclos",
]
