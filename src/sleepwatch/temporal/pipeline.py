"""End-to-end Phase 3 temporal analysis pipeline independent of webcam I/O."""

from __future__ import annotations

from dataclasses import dataclass

from sleepwatch.calibration import CalibrationBaseline
from sleepwatch.classification.rule_classifier import ClassificationResult, RuleClassifier
from sleepwatch.config import TemporalConfig
from sleepwatch.features.feature_extractor import FrameFeatures
from sleepwatch.temporal.blink_detector import BlinkDetector, BlinkDetectorState
from sleepwatch.temporal.head_nod_detector import HeadNodDetector, HeadNodDetectorState
from sleepwatch.temporal.temporal_tracker import TemporalTracker, TrackedSample
from sleepwatch.temporal.window_analyzer import WindowAnalyzer, WindowSummary
from sleepwatch.temporal.yawn_detector import YawnDetector, YawnDetectorState


@dataclass(frozen=True)
class TemporalPipelineResult:
    """Complete Phase 3 temporal output for a single processed frame."""

    features: FrameFeatures
    tracked_sample: TrackedSample
    blink_state: BlinkDetectorState
    yawn_state: YawnDetectorState
    head_nod_state: HeadNodDetectorState
    window_summary: WindowSummary
    classification: ClassificationResult


class TemporalAnalysisPipeline:
    """Orchestrates rolling tracking, event detectors, window aggregation, and rules."""

    def __init__(
        self,
        baseline: CalibrationBaseline | None = None,
        config: TemporalConfig | None = None,
    ) -> None:
        self.baseline = baseline
        self.config = config or TemporalConfig()

        self.tracker = TemporalTracker(
            max_history_ms=self.config.max_history_ms,
            max_frame_gap_ms=self.config.max_frame_gap_ms,
            max_samples=self.config.max_tracked_samples,
        )
        self.blink_detector = BlinkDetector(baseline=baseline, config=self.config)
        self.yawn_detector = YawnDetector(baseline=baseline, config=self.config)
        self.head_nod_detector = HeadNodDetector(baseline=baseline, config=self.config)
        self.window_analyzer = WindowAnalyzer(baseline=baseline, config=self.config)
        self.classifier = RuleClassifier(config=self.config)

    def reset(self) -> None:
        """Reset all temporal buffers, detectors, and classifier state."""
        self.tracker.reset()
        self.blink_detector.reset()
        self.yawn_detector.reset()
        self.head_nod_detector.reset()
        self.classifier.reset()

    def process(self, features: FrameFeatures) -> TemporalPipelineResult:
        """Process one frame's FrameFeatures and return updated temporal analysis."""
        sample = self.tracker.add(features)
        blink_state = self.blink_detector.update(sample)
        yawn_state = self.yawn_detector.update(sample)
        head_nod_state = self.head_nod_detector.update(sample)

        summary = self.window_analyzer.analyze(
            timestamp_ms=sample.timestamp_ms,
            tracker=self.tracker,
            blink_detector=self.blink_detector,
            blink_state=blink_state,
            yawn_detector=self.yawn_detector,
            head_nod_detector=self.head_nod_detector,
            head_nod_state=head_nod_state,
        )
        classification = self.classifier.classify(summary)

        return TemporalPipelineResult(
            features=features,
            tracked_sample=sample,
            blink_state=blink_state,
            yawn_state=yawn_state,
            head_nod_state=head_nod_state,
            window_summary=summary,
            classification=classification,
        )
