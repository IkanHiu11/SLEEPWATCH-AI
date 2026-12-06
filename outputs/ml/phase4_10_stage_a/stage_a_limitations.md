# Phase 4.1.10 — Stage A Technical Pilot Limitations & Boundaries

## 1. Unverified Physical Runtime Scope (Stage 0 Pending)

- **Physical Webcam Hardware Untested in This Phase:** All automated checks executed on deterministic/mocked test suites (`pytest`) and `--check-only` CLI probes inside the software environment. Real USB/integrated webcam frame timing, OS camera release latency, USB bandwidth drops, and autofocus flicker have **not** yet been observed during Stage 0 (`desk_validation_results.md` = `PENDING`).
- **Real Browser Session Untested:** Live MJPEG/stream preview rendering and interactive operator workflow in a physical Chrome/Edge window on Windows must still be confirmed during Stage 0.

## 2. Scientific & Sample-Size Boundaries of Stage A

- **Not a Clinical or Population Validation Study:** Even after Stage A reaches completion with `3–5` technical volunteers (`P001`–`P005`), that sample is strictly an engineering/instrumentation feasibility pilot.
- **No Threshold Tuning or Production Release Basis:** Neither Stage 0 nor Stage A provides sufficient statistical power or ground-truth alertness labels to recalibrate `src/sleepwatch/calibration.py` production thresholds or approve experimental ML models for live deployment.
- **No Cross-Subject Generalization Claims:** Phase 4.1.6 findings regarding cross-subject variation remain unresolved and out of scope for Stage A technical verification.

## 3. Known Non-Blocking Operational Caveats

- **`--host` Override Risk:** `run_pilot_ui.py` defaults to `127.0.0.1`, but accepts `--host` CLI arguments; operator discipline is required never to bind to external network interfaces.
- **Immediate Start Error Input Behavior:** In `scripts/calibration_pilot/web/app.js`, an immediate `503` device-open failure leaves the entered `recordingId` unchanged in the form until **Suggest Next IDs** is clicked or the ID is manually incremented (`409 Conflict` protects the failed audit folder from overwrite).
- **Large Local `.avi` Size Under Opt-In Raw Video:** Enabling consented `MJPG` `.avi` raw capture increases disk usage substantially and must remain disabled by default and deleted promptly via `/api/raw_video/delete` after inspection.
