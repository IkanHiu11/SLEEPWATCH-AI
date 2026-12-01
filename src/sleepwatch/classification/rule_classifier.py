"""Transparent, hysteresis-stabilized rule-based alertness classifier."""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum
from typing import TYPE_CHECKING

from sleepwatch.config import TemporalConfig

if TYPE_CHECKING:
    from sleepwatch.temporal.window_analyzer import WindowSummary


class AlertnessState(str, Enum):
    """Supported meeting alertness estimation tiers plus UNKNOWN."""

    ALERT = "ALERT"
    SLIGHTLY_DROWSY = "SLIGHTLY_DROWSY"
    HIGHLY_DROWSY = "HIGHLY_DROWSY"
    POSSIBLE_SLEEP = "POSSIBLE_SLEEP"
    UNKNOWN = "UNKNOWN"


_SEVERITY_ORDER: dict[AlertnessState, int] = {
    AlertnessState.ALERT: 0,
    AlertnessState.SLIGHTLY_DROWSY: 1,
    AlertnessState.HIGHLY_DROWSY: 2,
    AlertnessState.POSSIBLE_SLEEP: 3,
}


@dataclass(frozen=True)
class ClassificationResult:
    """Output of RuleClassifier including state, rule-based confidence, and evidence."""

    timestamp_ms: int
    state: AlertnessState
    raw_candidate_state: AlertnessState
    confidence: float
    evidence: list[str]
    explanation: str


class RuleClassifier:
    """Estimates alertness states from rolling temporal summaries.

    Important scope notes:
    - Never classifies from a single isolated frame.
    - Returns ``UNKNOWN`` whenever valid observation time or face tracking is insufficient.
    - ``POSSIBLE_SLEEP`` is solely a rule-based warning triggered by sustained eye closure
      and supporting visible cues; it does NOT confirm physiological sleep and is NOT
      a medical diagnostic tool.
    """

    def __init__(self, config: TemporalConfig | None = None) -> None:
        self.config = config or TemporalConfig()
        self._current_state: AlertnessState = AlertnessState.UNKNOWN
        self._pending_state: AlertnessState | None = None
        self._pending_since_ms: int | None = None

    @property
    def current_state(self) -> AlertnessState:
        """Return the current stabilized alertness state."""
        return self._current_state

    def reset(self) -> None:
        """Reset classifier state and hysteresis timers."""
        self._current_state = AlertnessState.UNKNOWN
        self._pending_state = None
        self._pending_since_ms = None

    def _evaluate_candidate(
        self, summary: WindowSummary
    ) -> tuple[AlertnessState, float, list[str]]:
        cfg = self.config

        # 1. Check data sufficiency before classifying
        if (
            summary.time_since_last_face_ms is not None
            and summary.time_since_last_face_ms > cfg.max_face_absent_ms
        ):
            absent_s = summary.time_since_last_face_ms / 1000.0
            return (
                AlertnessState.UNKNOWN,
                0.0,
                [f"Face absent for {absent_s:.1f}s (>{cfg.max_face_absent_ms / 1000.0:.1f}s limit)"],
            )

        if summary.valid_observation_ms < cfg.min_valid_observation_ms or summary.perclos is None:
            obs_s = summary.valid_observation_ms / 1000.0
            req_s = cfg.min_valid_observation_ms / 1000.0
            return (
                AlertnessState.UNKNOWN,
                0.0,
                [f"Insufficient valid observation ({obs_s:.1f}s / {req_s:.1f}s required)"],
            )

        if summary.missing_face_percentage > cfg.max_missing_face_percentage:
            return (
                AlertnessState.UNKNOWN,
                0.0,
                [
                    f"Tracking interrupted ({summary.missing_face_percentage:.0f}% missing face "
                    f"> {cfg.max_missing_face_percentage:.0f}%)"
                ],
            )

        perclos = summary.perclos
        prolonged_total = summary.prolonged_closure_count + (
            1 if summary.active_closure_duration_ms >= cfg.prolonged_closure_duration_ms else 0
        )
        avg_blink_ms = summary.average_blink_duration_ms or 0.0
        yawns = summary.possible_yawn_count
        nods = summary.head_nod_count

        # 2. POSSIBLE_SLEEP warning: requires sustained continuous eye closure (never 1 frame)
        if summary.active_closure_duration_ms >= cfg.possible_sleep_closure_ms:
            evidence = [
                f"Continuous eye closure {summary.active_closure_duration_ms / 1000.0:.1f}s",
                f"PERCLOS {perclos:.1f}%",
            ]
            if summary.active_head_down_ms >= cfg.head_nod_min_duration_ms:
                evidence.append(f"Head down {summary.active_head_down_ms / 1000.0:.1f}s")
            if nods > 0:
                evidence.append(f"{nods} head nod(s)")
            if yawns > 0:
                evidence.append(f"{yawns} possible yawn(s)")

            extra_cues = (
                (0.10 if perclos >= cfg.perclos_highly_drowsy_pct else 0.0)
                + (0.08 if summary.active_head_down_ms >= cfg.head_nod_min_duration_ms else 0.0)
                + (0.05 if nods > 0 else 0.0)
            )
            confidence = min(0.95, 0.72 + extra_cues)
            return AlertnessState.POSSIBLE_SLEEP, confidence, evidence

        # 3. HIGHLY_DROWSY: strong or multiple converging temporal cues
        highly_drowsy_reasons: list[str] = []
        if perclos >= cfg.perclos_highly_drowsy_pct:
            highly_drowsy_reasons.append(f"High PERCLOS ({perclos:.1f}%)")
        if summary.prolonged_closure_count >= 2:
            highly_drowsy_reasons.append(f"{summary.prolonged_closure_count} prolonged eye closures")
        if (
            prolonged_total >= 1
            and (
                perclos >= cfg.perclos_slightly_drowsy_pct
                or nods >= 1
                or yawns >= 2
            )
        ):
            if summary.active_closure_duration_ms >= cfg.prolonged_closure_duration_ms:
                highly_drowsy_reasons.append(
                    f"Active prolonged closure ({summary.active_closure_duration_ms / 1000.0:.1f}s)"
                )
            elif summary.prolonged_closure_count >= 1:
                highly_drowsy_reasons.append("Prolonged eye closure + supporting fatigue cues")
        if nods >= 2 and (perclos >= cfg.perclos_slightly_drowsy_pct or yawns >= 1):
            highly_drowsy_reasons.append(f"{nods} head nods with fatigue indicators")

        if highly_drowsy_reasons:
            if nods > 0 and f"{nods} head nod" not in " ".join(highly_drowsy_reasons):
                highly_drowsy_reasons.append(f"{nods} head nod(s)")
            if yawns > 0:
                highly_drowsy_reasons.append(f"{yawns} possible yawn(s)")
            confidence = min(0.90, 0.65 + 0.08 * len(highly_drowsy_reasons))
            return AlertnessState.HIGHLY_DROWSY, confidence, highly_drowsy_reasons

        # 4. SLIGHTLY_DROWSY: moderate or emerging multi-cue fatigue indicators
        slightly_reasons: list[str] = []
        if perclos >= cfg.perclos_slightly_drowsy_pct:
            slightly_reasons.append(f"Elevated PERCLOS ({perclos:.1f}%)")
        if prolonged_total >= 1:
            slightly_reasons.append("Prolonged eye closure detected")
        if yawns >= 2:
            slightly_reasons.append(f"{yawns} possible yawns")
        if yawns >= 1 and (
            perclos >= 8.0 or avg_blink_ms >= cfg.slow_blink_duration_ms or nods >= 1
        ):
            slightly_reasons.append(f"{yawns} possible yawn + eye/head cue")
        if nods >= 1 and (perclos >= 8.0 or avg_blink_ms >= cfg.slow_blink_duration_ms):
            slightly_reasons.append(f"{nods} head nod + eye cue")
        if avg_blink_ms >= cfg.slow_blink_duration_ms and perclos >= 10.0:
            slightly_reasons.append(f"Slow avg blink ({avg_blink_ms:.0f}ms)")

        if slightly_reasons:
            confidence = min(0.85, 0.58 + 0.08 * len(slightly_reasons))
            return AlertnessState.SLIGHTLY_DROWSY, confidence, slightly_reasons

        # 5. ALERT: sufficient data and no drowsiness cues triggered
        alert_evidence = [
            f"PERCLOS {perclos:.1f}%",
            f"Blinks {summary.blink_count}",
        ]
        if yawns == 1:
            alert_evidence.append("1 isolated possible yawn (no eye fatigue)")
        if nods == 1:
            alert_evidence.append("1 isolated head movement (no eye fatigue)")
        return AlertnessState.ALERT, 0.85, alert_evidence

    def classify(self, summary: WindowSummary) -> ClassificationResult:
        """Classify alertness with hysteresis/persistence stabilization."""
        ts = summary.timestamp_ms
        candidate, confidence, evidence = self._evaluate_candidate(summary)
        cfg = self.config

        if candidate == AlertnessState.UNKNOWN:
            self._current_state = AlertnessState.UNKNOWN
            self._pending_state = None
            self._pending_since_ms = None
        elif self._current_state == AlertnessState.UNKNOWN:
            self._current_state = candidate
            self._pending_state = None
            self._pending_since_ms = None
        elif candidate == self._current_state:
            self._pending_state = None
            self._pending_since_ms = None
        else:
            if candidate == AlertnessState.POSSIBLE_SLEEP:
                required_ms = cfg.possible_sleep_persistence_ms
            elif _SEVERITY_ORDER[candidate] > _SEVERITY_ORDER[self._current_state]:
                required_ms = cfg.escalation_persistence_ms
            else:
                required_ms = cfg.recovery_persistence_ms

            if required_ms == 0:
                self._current_state = candidate
                self._pending_state = None
                self._pending_since_ms = None
            else:
                if self._pending_state != candidate:
                    self._pending_state = candidate
                    self._pending_since_ms = ts
                assert self._pending_since_ms is not None
                if (ts - self._pending_since_ms) >= required_ms:
                    self._current_state = candidate
                    self._pending_state = None
                    self._pending_since_ms = None

        explanation = "; ".join(evidence)
        if self._pending_state is not None and self._pending_state != self._current_state:
            explanation = f"{explanation} [stabilizing -> {self._pending_state.value}]"

        return ClassificationResult(
            timestamp_ms=ts,
            state=self._current_state,
            raw_candidate_state=candidate,
            confidence=confidence,
            evidence=evidence,
            explanation=explanation,
        )
