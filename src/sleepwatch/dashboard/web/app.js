(() => {
  const STATE_COLORS = {
    ALERT: "#22c55e",
    SLIGHTLY_DROWSY: "#eab308",
    HIGHLY_DROWSY: "#f97316",
    POSSIBLE_SLEEP: "#ef4444",
    UNKNOWN: "#64748b",
  };

  let lastLoadedSession = null;
  let lastAutoLoadedSummaryId = null;
  let timelineChartData = [];
  let isStreamAttached = false;
  let currentAudioMuted = false;
  let draggingWarningSlider = false;
  let draggingCriticalSlider = false;

  const AUDIO_STATES = new Set(["SILENT", "WARNING", "CRITICAL", "MUTED"]);

  const $ = (id) => document.getElementById(id);

  async function downloadExport(url, fallbackFilename) {
    try {
      const res = await fetch(url);
      if (!res.ok) {
        let errMsg = `Export failed (HTTP ${res.status})`;
        try {
          const errJson = await res.json();
          if (errJson && errJson.error) errMsg = `Export failed: ${errJson.error}`;
        } catch (_) {
          // Ignore non-JSON error body
        }
        showBanner(errMsg, false);
        return;
      }
      const blob = await res.blob();
      const disp = res.headers.get("Content-Disposition") || "";
      const match = disp.match(/filename="?([^"]+)"?/i);
      const filename = match ? match[1] : fallbackFilename;

      const objUrl = URL.createObjectURL(blob);
      const link = document.createElement("a");
      link.href = objUrl;
      link.download = filename;
      document.body.appendChild(link);
      link.click();
      link.remove();
      URL.revokeObjectURL(objUrl);
      showBanner(`Exported ${filename}.`, true);
    } catch (err) {
      showBanner(`Export failed: ${err.message}`, false);
    }
  }

  function fmt(v, digits = 3, suffix = "") {
    if (v === null || v === undefined || Number.isNaN(v)) return "N/A";
    return `${Number(v).toFixed(digits)}${suffix}`;
  }

  function fmtTimer(sec) {
    const total = Math.max(0, Math.floor(sec || 0));
    const mm = String(Math.floor(total / 60)).padStart(2, "0");
    const ss = String(total % 60).padStart(2, "0");
    return `${mm}:${ss}`;
  }

  function showBanner(msg, isInfo = false) {
    const el = $("alertBanner");
    if (!msg) {
      el.classList.add("hidden");
      el.textContent = "";
      return;
    }
    el.textContent = msg;
    el.classList.remove("hidden");
    el.classList.toggle("info", isInfo);
  }

  function setAudioBadge(el, alertState) {
    if (!el) return;
    const valid = AUDIO_STATES.has(alertState) ? alertState : "SILENT";
    el.textContent = valid;
    el.className = `audio-pill audio-${valid}`;
  }

  function renderAudioStatus(audio) {
    if (!audio) return;
    const alertState = audio.alert_state || "SILENT";
    currentAudioMuted = Boolean(audio.muted);

    setAudioBadge($("ovAudioState"), alertState);
    setAudioBadge($("liveAudioStateBadge"), alertState);
    setAudioBadge($("setAudioAlertState"), alertState);

    document.querySelectorAll("[data-audio-legend]").forEach((el) => {
      el.classList.toggle("active-legend", el.dataset.audioLegend === alertState);
    });

    if ($("setAudioEnabled")) {
      $("setAudioEnabled").checked = Boolean(audio.audio_enabled);
    }
    if ($("setAudioEnabledLabel")) {
      $("setAudioEnabledLabel").textContent = audio.audio_enabled
        ? "Enabled (alerts driven strictly by RuleClassifier)"
        : "Disabled by default (driven strictly by RuleClassifier)";
    }

    const muteBtn = $("btnAudioMute");
    if (muteBtn) {
      muteBtn.textContent = currentAudioMuted ? "Unmute Audio" : "Mute Audio";
      muteBtn.setAttribute("aria-pressed", String(currentAudioMuted));
    }
    const quickMuteBtn = $("btnQuickMute");
    if (quickMuteBtn) {
      quickMuteBtn.textContent = currentAudioMuted ? "Unmute" : "Mute";
      quickMuteBtn.setAttribute("aria-pressed", String(currentAudioMuted));
    }
    if ($("setAudioMuteState")) {
      $("setAudioMuteState").textContent = currentAudioMuted
        ? `Muted — underlying detection (${audio.detection_state || "UNKNOWN"}) preserved.`
        : "Unmuted — active only for HIGHLY_DROWSY / POSSIBLE_SLEEP when enabled.";
    }

    if ($("liveAudioSummary")) {
      if (!audio.device_available) {
        $("liveAudioSummary").textContent = "Audio device unavailable";
      } else if (currentAudioMuted) {
        $("liveAudioSummary").textContent = "Audio MUTED";
      } else if (!audio.audio_enabled) {
        $("liveAudioSummary").textContent = "Audio OFF (Rule-Based Only)";
      } else {
        $("liveAudioSummary").textContent = `Audio ON (${alertState})`;
      }
    }

    if (!draggingWarningSlider && $("setWarningVolume") && audio.warning_volume_pct !== undefined) {
      $("setWarningVolume").value = audio.warning_volume_pct;
      if ($("valWarningVolume")) $("valWarningVolume").textContent = `${audio.warning_volume_pct}%`;
    }
    if (!draggingCriticalSlider && $("setCriticalVolume") && audio.critical_volume_pct !== undefined) {
      $("setCriticalVolume").value = audio.critical_volume_pct;
      if ($("valCriticalVolume")) $("valCriticalVolume").textContent = `${audio.critical_volume_pct}%`;
    }

    const devBox = $("audioDeviceNotice");
    if (devBox && $("audioDeviceStatusText")) {
      const warnDev = !audio.device_available || Boolean(audio.degraded);
      devBox.classList.toggle("audio-status-warn", warnDev);
      $("audioDeviceStatusText").textContent = audio.device_status_message || "Unknown";
    }

    const speechBox = $("audioSpeechNotice");
    if (speechBox && $("audioSpeechStatusText")) {
      speechBox.classList.toggle("audio-status-info", !audio.speech_available);
      speechBox.classList.toggle("audio-status-warn", Boolean(audio.speech_degraded));
      $("audioSpeechStatusText").textContent =
        audio.speech_status_message || "Offline speech announcements unavailable.";
    }

    if ($("setSpeechEnabled")) {
      $("setSpeechEnabled").disabled = !audio.speech_available;
      $("setSpeechEnabled").checked = Boolean(audio.speech_enabled && audio.speech_available);
    }
    if ($("setSpeechEnabledLabel")) {
      $("setSpeechEnabledLabel").textContent = !audio.speech_available
        ? "Unavailable (no offline TTS engine)"
        : (audio.speech_enabled ? "Enabled (tone + offline SAPI speech)" : "Disabled by default");
    }
    if ($("setSpeechCooldownSec") && document.activeElement !== $("setSpeechCooldownSec")) {
      if (audio.speech_cooldown_ms !== undefined) {
        $("setSpeechCooldownSec").value = Math.round(Number(audio.speech_cooldown_ms) / 1000);
      }
    }
    const voiceSel = $("setSpeechVoice");
    if (voiceSel) {
      const voices = audio.available_voices || [];
      if (audio.speech_available && voices.length > 0) {
        voiceSel.classList.remove("hidden");
        const curVoice = audio.speech_voice || "";
        const opts = [`<option value="">Default Voice (${voices[0]})</option>`].concat(
          voices.map((v) => `<option value="${v}" ${v === curVoice ? "selected" : ""}>${v}</option>`)
        );
        voiceSel.innerHTML = opts.join("");
      } else {
        voiceSel.classList.add("hidden");
      }
    }
  }

  async function updateAudioSettings(payload) {
    try {
      const updated = await apiJson("/api/audio/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(payload),
      });
      renderAudioStatus(updated);
      if ($("audioFeedback")) $("audioFeedback").textContent = "Audio settings applied cleanly without restarting monitoring.";
    } catch (err) {
      if ($("audioFeedback")) $("audioFeedback").textContent = `Error: ${err.message}`;
      loadSettings();
    }
  }

  async function toggleMuteAudio() {
    const endpoint = currentAudioMuted ? "/api/audio/unmute" : "/api/audio/mute";
    try {
      const updated = await apiJson(endpoint, {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: "{}",
      });
      renderAudioStatus(updated);
      if ($("audioFeedback")) {
        $("audioFeedback").textContent = updated.muted ? "Audio alerts muted." : "Audio alerts unmuted.";
      }
    } catch (err) {
      if ($("audioFeedback")) $("audioFeedback").textContent = `Mute update failed: ${err.message}`;
    }
  }

  function setStateBadge(el, state) {
    const valid = STATE_COLORS[state] ? state : "UNKNOWN";
    el.textContent = valid;
    el.className = `state-pill state-${valid}`;
  }

  // Tab navigation
  document.querySelectorAll(".nav-btn").forEach((btn) => {
    btn.addEventListener("click", () => {
      const target = btn.dataset.tab;
      document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
      document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
      btn.classList.add("active");
      $(`tab-${target}`).classList.add("active");
      if (target === "history") loadHistory();
      if (target === "settings") loadSettings();
      if (target === "analytics" && lastLoadedSession) renderAnalytics(lastLoadedSession);
    });
  });

  async function apiJson(url, options = {}) {
    const res = await fetch(url, options);
    const data = await res.json();
    if (!res.ok) {
      throw new Error(data.error || `HTTP ${res.status}`);
    }
    return data;
  }

  // Controls
  $("btnStart").addEventListener("click", async () => {
    const camIdx = Number($("quickCameraIndex").value || 0);
    $("btnStart").disabled = true;
    showBanner(null);
    try {
      await apiJson("/api/monitoring/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ camera_index: camIdx }),
      });
      await pollState();
    } catch (err) {
      showBanner(`Could not start monitoring: ${err.message}`);
      $("btnStart").disabled = false;
    }
  });

  $("btnStop").addEventListener("click", async () => {
    $("btnStop").disabled = true;
    try {
      const resp = await apiJson("/api/monitoring/stop", { method: "POST" });
      if (resp.summary) {
        const detail = await apiJson(`/api/sessions/${encodeURIComponent(resp.summary.session_id)}`);
        lastLoadedSession = detail;
        renderAnalytics(detail);
        showBanner(`Session ${resp.summary.session_id} saved. View summary in Session Analytics.`, true);
      }
      await pollState();
    } catch (err) {
      showBanner(`Stop failed: ${err.message}`);
    }
  });

  $("btnRefreshHistory").addEventListener("click", loadHistory);

  $("btnProbeCameras").addEventListener("click", async () => {
    $("probeResult").textContent = "Scanning camera indices 0..3...";
    try {
      const data = await apiJson("/api/cameras/probe", { method: "POST" });
      const list = data.available_cameras || [];
      $("probeResult").textContent = list.length
        ? `Detected camera index(es): ${list.join(", ")}`
        : "No available camera devices detected on indices 0..3.";
    } catch (err) {
      $("probeResult").textContent = `Scan unavailable: ${err.message}`;
    }
  });

  $("btnSaveSettings").addEventListener("click", async () => {
    const camIdx = Number($("setCameraIndex").value || 0);
    const mlChecked = $("setMlEnabled").checked;
    const mlModel = $("setMlModel").value || null;
    try {
      const updated = await apiJson("/api/settings", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          camera_index: camIdx,
          ml_enabled: mlChecked,
          ml_model_name: mlModel,
        }),
      });
      $("quickCameraIndex").value = updated.camera_index;
      $("settingsFeedback").textContent = "Settings saved.";
      loadSettings();
    } catch (err) {
      $("settingsFeedback").textContent = `Error: ${err.message}`;
    }
  });

  if ($("setAudioEnabled")) {
    $("setAudioEnabled").addEventListener("change", () => {
      updateAudioSettings({ audio_enabled: Boolean($("setAudioEnabled").checked) });
    });
  }

  if ($("btnAudioMute")) {
    $("btnAudioMute").addEventListener("click", toggleMuteAudio);
  }
  if ($("btnQuickMute")) {
    $("btnQuickMute").addEventListener("click", toggleMuteAudio);
  }

  if ($("setWarningVolume")) {
    $("setWarningVolume").addEventListener("pointerdown", () => { draggingWarningSlider = true; });
    $("setWarningVolume").addEventListener("pointerup", () => { draggingWarningSlider = false; });
    $("setWarningVolume").addEventListener("blur", () => { draggingWarningSlider = false; });
    $("setWarningVolume").addEventListener("input", () => {
      draggingWarningSlider = true;
      if ($("valWarningVolume")) $("valWarningVolume").textContent = `${$("setWarningVolume").value}%`;
    });
    $("setWarningVolume").addEventListener("change", () => {
      draggingWarningSlider = false;
      const val = Number($("setWarningVolume").value) / 100;
      updateAudioSettings({ warning_volume: val });
    });
  }

  if ($("setCriticalVolume")) {
    $("setCriticalVolume").addEventListener("pointerdown", () => { draggingCriticalSlider = true; });
    $("setCriticalVolume").addEventListener("pointerup", () => { draggingCriticalSlider = false; });
    $("setCriticalVolume").addEventListener("blur", () => { draggingCriticalSlider = false; });
    $("setCriticalVolume").addEventListener("input", () => {
      draggingCriticalSlider = true;
      if ($("valCriticalVolume")) $("valCriticalVolume").textContent = `${$("setCriticalVolume").value}%`;
    });
    $("setCriticalVolume").addEventListener("change", () => {
      draggingCriticalSlider = false;
      const val = Number($("setCriticalVolume").value) / 100;
      updateAudioSettings({ critical_volume: val });
    });
  }

  if ($("setSpeechEnabled")) {
    $("setSpeechEnabled").addEventListener("change", () => {
      updateAudioSettings({ speech_enabled: Boolean($("setSpeechEnabled").checked) });
    });
  }

  if ($("setSpeechCooldownSec")) {
    $("setSpeechCooldownSec").addEventListener("change", () => {
      const sec = Math.max(0, Math.round(Number($("setSpeechCooldownSec").value || 0)));
      updateAudioSettings({ speech_cooldown_ms: sec * 1000 });
    });
  }

  if ($("setSpeechVoice")) {
    $("setSpeechVoice").addEventListener("change", () => {
      const voice = $("setSpeechVoice").value || null;
      updateAudioSettings({ speech_voice: voice });
    });
  }

  function renderLiveTrend(points) {
    const canvas = $("liveTrendCanvas");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);

    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    // Reference grid lines
    ctx.strokeStyle = "#1e293b";
    ctx.lineWidth = 1;
    [25, 50, 75].forEach((pct) => {
      const y = h - (pct / 100) * (h - 16) - 8;
      ctx.beginPath();
      ctx.moveTo(0, y);
      ctx.lineTo(w, y);
      ctx.stroke();
    });

    if (!points || points.length < 2) {
      ctx.fillStyle = "#64748b";
      ctx.font = "12px sans-serif";
      ctx.fillText("Waiting for temporal samples...", 14, h / 2);
      return;
    }

    const drawSeries = (getter, color) => {
      ctx.strokeStyle = color;
      ctx.lineWidth = 2;
      ctx.beginPath();
      let started = false;
      points.forEach((pt, idx) => {
        const val = getter(pt);
        if (val === null || val === undefined) {
          started = false;
          return;
        }
        const x = (idx / Math.max(1, points.length - 1)) * (w - 16) + 8;
        const clamped = Math.max(0, Math.min(100, val));
        const y = h - (clamped / 100) * (h - 16) - 8;
        if (!started) {
          ctx.moveTo(x, y);
          started = true;
        } else {
          ctx.lineTo(x, y);
        }
      });
      ctx.stroke();
    };

    drawSeries((p) => (p.average_ear !== null ? p.average_ear * 100 : null), "#3b82f6");
    drawSeries((p) => p.perclos, "#06b6d4");
  }

  function renderAlertList(container, events) {
    if (!events || events.length === 0) {
      container.innerHTML = `<div class="empty-msg">No state transitions recorded yet.</div>`;
      return;
    }
    container.innerHTML = events
      .slice(0, 40)
      .map((ev) => {
        const fromText = ev.from_state ? `${ev.from_state} &rarr; ` : "";
        return `
          <div class="alert-row">
            <span class="mono">${fmtTimer(ev.elapsed_sec)}</span>
            <span class="state-pill state-${ev.to_state}">${fromText}${ev.to_state}</span>
            <span class="alert-reason">${ev.reason || ""}</span>
            <span class="chip-muted">${ev.mode || "RULE_BASED"}</span>
          </div>
        `;
      })
      .join("");
  }

  function updateUI(state) {
    const active = state.status === "MONITORING" || state.status === "STARTING";
    $("ovMonitoring").textContent = state.status;
    $("ovCamera").textContent = state.camera_connected
      ? `Connected (#${state.camera_index})`
      : `Disconnected (#${state.camera_index})`;
    $("ovMode").textContent = state.inference_mode === "RULE_BASED"
      ? "Rule-Based"
      : "Rule + Exp. ML";

    const m = state.metrics || {};
    $("ovFace").textContent = active ? (m.face_detected ? "DETECTED" : "NOT DETECTED") : "N/A";
    $("ovTimer").textContent = fmtTimer(m.elapsed_sec);
    setStateBadge($("ovState"), m.alertness_state);
    setStateBadge($("liveStateBadge"), m.alertness_state);

    $("liveFps").textContent = Number(state.live_fps || 0).toFixed(1);
    $("liveRuleConf").textContent = m.alertness_state === "UNKNOWN"
      ? "Conf: N/A"
      : `Rule score: ${fmt(m.rule_confidence, 2)}`;
    $("liveExplanation").textContent = m.explanation || "N/A";

    const mfNotice = $("multiFaceNotice");
    if (active && m.multi_face_detected) {
      mfNotice.classList.remove("hidden");
      mfNotice.textContent = `Multiple faces detected (${m.num_faces}) — monitoring primary face #1 only.`;
    } else {
      mfNotice.classList.add("hidden");
    }

    const mlRow = $("experimentalMlRow");
    if (m.ml_prediction) {
      mlRow.classList.remove("hidden");
      mlRow.textContent = `Experimental ML (${m.ml_prediction.model_name}): ${m.ml_prediction.predicted_label} — ${m.ml_prediction.reason}`;
    } else {
      mlRow.classList.add("hidden");
    }

    $("btnStart").disabled = active;
    $("btnStop").disabled = !active;
    $("quickCameraIndex").disabled = active;

    const img = $("videoStream");
    const ph = $("videoPlaceholder");
    if (active) {
      if (!isStreamAttached) {
        img.src = `/api/stream?t=${Date.now()}`;
        isStreamAttached = true;
      }
      img.classList.remove("hidden");
      ph.classList.add("hidden");
    } else {
      if (isStreamAttached) {
        img.removeAttribute("src");
        isStreamAttached = false;
      }
      img.classList.add("hidden");
      ph.classList.remove("hidden");
    }

    if (state.last_error) {
      showBanner(state.last_error, false);
    }

    // Metrics tiles (display N/A whenever unavailable)
    $("mAvgEar").textContent = fmt(m.average_ear, 3);
    $("mLrEar").textContent =
      m.left_ear !== null && m.right_ear !== null
        ? `${fmt(m.left_ear, 3)} / ${fmt(m.right_ear, 3)}`
        : "N/A";
    $("mMar").textContent = fmt(m.mar, 3);
    $("mPerclos").textContent = m.perclos !== null ? fmt(m.perclos, 1, "%") : "N/A";
    $("mBlinks").textContent = `${m.blink_count ?? 0} / ${m.cumulative_blinks ?? 0}`;
    $("mBlinkRate").textContent =
      m.blink_rate_per_min !== null ? fmt(m.blink_rate_per_min, 1, "/m") : "N/A";
    $("mBlinkDur").textContent =
      m.average_blink_duration_ms !== null ? fmt(m.average_blink_duration_ms, 0, " ms") : "N/A";
    $("mProlonged").textContent = `${m.prolonged_closure_count ?? 0}`;
    $("mYawns").textContent = `${m.possible_yawn_count ?? 0} / ${m.cumulative_yawns ?? 0}`;
    $("mNods").textContent = `${m.head_nod_count ?? 0} / ${m.cumulative_nods ?? 0}`;
    $("mPose").textContent =
      m.pitch !== null && m.yaw !== null && m.roll !== null
        ? `${fmt(m.pitch, 1)} / ${fmt(m.yaw, 1)} / ${fmt(m.roll, 1)}°`
        : "N/A";
    $("mObsQuality").textContent =
      active && m.missing_face_percentage !== null
        ? `${(100 - Number(m.missing_face_percentage)).toFixed(0)}% valid`
        : "N/A";

    document.querySelectorAll("[data-legend]").forEach((el) => {
      el.classList.toggle("active-legend", el.dataset.legend === m.alertness_state);
    });

    renderLiveTrend(state.recent_chart_points || []);
    renderAlertList($("liveAlertList"), state.alert_events || []);
    if (state.audio) {
      renderAudioStatus(state.audio);
    }

    if (
      state.last_completed_summary &&
      state.status === "IDLE" &&
      state.last_completed_summary.session_id !== lastAutoLoadedSummaryId
    ) {
      const targetSid = state.last_completed_summary.session_id;
      lastAutoLoadedSummaryId = targetSid;
      apiJson(`/api/sessions/${encodeURIComponent(targetSid)}`)
        .then((detail) => {
          lastLoadedSession = detail;
          renderAnalytics(detail);
        })
        .catch(() => {});
    }
  }

  async function pollState() {
    try {
      const state = await apiJson("/api/state");
      updateUI(state);
    } catch (_) {
      // Ignore transient poll errors during shutdown
    }
  }

  // Session Analytics Rendering
  function renderAnalytics(detail) {
    const s = detail.summary;
    const rows = detail.timeline || [];
    timelineChartData = rows;

    $("analyticsSubtitle").textContent = `Session ${s.session_id} (${s.inference_mode})`;
    $("analyticsExportGroup").classList.remove("hidden");
    $("btnExportCsv").onclick = () =>
      downloadExport(
        `/api/sessions/${encodeURIComponent(s.session_id)}/export/csv`,
        `${s.session_id}_timeline.csv`
      );
    $("btnExportJson").onclick = () =>
      downloadExport(
        `/api/sessions/${encodeURIComponent(s.session_id)}/export/json`,
        `${s.session_id}_report.json`
      );

    const kpis = [
      ["Session ID", s.session_id],
      ["Total Duration", fmtTimer(s.total_duration_ms / 1000)],
      ["Valid Observation", fmtTimer(s.valid_observation_ms / 1000)],
      ["Obs. Quality", s.observation_quality_pct !== null ? `${s.observation_quality_pct}%` : "N/A"],
      ["Total Blinks", s.total_blinks],
      ["Blink Rate", s.blink_rate_per_min !== null ? `${s.blink_rate_per_min}/min` : "N/A"],
      ["Possible Yawns", s.possible_yawns],
      ["Head Nods", s.head_nods],
      ["Alert Events", (s.alert_events || []).length],
      ["Mode", s.inference_mode],
    ];
    $("analyticsKpis").innerHTML = kpis
      .map(
        ([lbl, val]) => `
          <div class="metric-tile">
            <span class="m-label">${lbl}</span>
            <span class="m-val mono small-val">${val}</span>
          </div>
        `
      )
      .join("");

    drawStateDistribution(s);
    drawTimelineStrip(rows);
    drawLineChart("chartPerclos", rows, (r) => r.perclos, "#06b6d4", 100, "%", [15, 30]);
    const maxBlinks = Math.max(5, ...rows.map((r) => r.cumulative_blinks || 0));
    drawLineChart("chartBlinks", rows, (r) => r.cumulative_blinks, "#3b82f6", maxBlinks, "");
    renderAlertList($("analyticsAlerts"), [...(s.alert_events || [])].reverse());
  }

  function drawStateDistribution(summary) {
    const canvas = $("chartStateDist");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    const pcts = summary.state_percentages || {};
    const durs = summary.state_durations_ms || {};
    const states = Object.keys(STATE_COLORS);

    let y = 24;
    states.forEach((st) => {
      const pct = Number(pcts[st] || 0);
      ctx.fillStyle = "#cbd5e1";
      ctx.font = "12px sans-serif";
      ctx.fillText(st, 12, y + 13);

      const barX = 155;
      const barW = w - 230;
      ctx.fillStyle = "#1e293b";
      ctx.fillRect(barX, y, barW, 18);
      ctx.fillStyle = STATE_COLORS[st];
      ctx.fillRect(barX, y, (pct / 100) * barW, 18);

      ctx.fillStyle = "#f1f5f9";
      ctx.fillText(`${pct.toFixed(1)}%`, barX + barW + 10, y + 13);
      y += 38;
    });

    $("stateDistTable").innerHTML = states
      .map(
        (st) => `
          <div class="dist-row">
            <span>${st}</span>
            <span class="mono">${((durs[st] || 0) / 1000).toFixed(1)}s (${Number(pcts[st] || 0).toFixed(1)}%)</span>
          </div>
        `
      )
      .join("");
  }

  function drawTimelineStrip(rows) {
    const canvas = $("chartTimeline");
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    if (!rows || rows.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.fillText("No timeline points available.", 16, h / 2);
      return;
    }

    const padX = 16;
    const barW = (w - padX * 2) / rows.length;
    rows.forEach((r, idx) => {
      ctx.fillStyle = STATE_COLORS[r.alertness_state] || STATE_COLORS.UNKNOWN;
      ctx.fillRect(padX + idx * barW, 40, Math.ceil(barW), h - 90);
    });

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText("0s", padX, h - 20);
    const lastSec = rows[rows.length - 1].elapsed_sec ?? 0;
    ctx.fillText(`${lastSec}s`, w - 55, h - 20);
  }

  $("chartTimeline").addEventListener("mousemove", (e) => {
    if (!timelineChartData.length) return;
    const rect = e.target.getBoundingClientRect();
    const ratio = Math.max(0, Math.min(1, (e.clientX - rect.left) / rect.width));
    const idx = Math.min(timelineChartData.length - 1, Math.floor(ratio * timelineChartData.length));
    const pt = timelineChartData[idx];
    $("timelineTooltip").textContent =
      `t=${pt.elapsed_sec}s | State=${pt.alertness_state} | PERCLOS=${pt.perclos ?? "N/A"}% | EAR=${pt.average_ear ?? "N/A"}`;
  });

  function drawLineChart(canvasId, rows, getter, color, maxVal, unit, refLines = []) {
    const canvas = $(canvasId);
    const ctx = canvas.getContext("2d");
    const w = canvas.width;
    const h = canvas.height;
    ctx.clearRect(0, 0, w, h);
    ctx.fillStyle = "#0b1220";
    ctx.fillRect(0, 0, w, h);

    const validPoints = rows.map((r, i) => ({ idx: i, val: getter(r), r })).filter((p) => p.val !== null && p.val !== undefined);
    if (validPoints.length === 0) {
      ctx.fillStyle = "#64748b";
      ctx.font = "13px sans-serif";
      ctx.fillText("No valid measurements available to plot.", 16, h / 2);
      return;
    }

    const padL = 36;
    const padR = 12;
    const padT = 14;
    const padB = 26;
    const plotW = w - padL - padR;
    const plotH = h - padT - padB;

    // Reference lines
    ctx.setLineDash([4, 4]);
    ctx.strokeStyle = "#334155";
    refLines.forEach((rv) => {
      const y = padT + plotH - (rv / maxVal) * plotH;
      ctx.beginPath();
      ctx.moveTo(padL, y);
      ctx.lineTo(w - padR, y);
      ctx.stroke();
      ctx.fillStyle = "#64748b";
      ctx.font = "10px monospace";
      ctx.fillText(`${rv}${unit}`, 4, y + 3);
    });
    ctx.setLineDash([]);

    ctx.strokeStyle = color;
    ctx.lineWidth = 2.2;
    ctx.beginPath();
    let started = false;
    rows.forEach((r, idx) => {
      const val = getter(r);
      if (val === null || val === undefined) {
        started = false;
        return;
      }
      const x = padL + (idx / Math.max(1, rows.length - 1)) * plotW;
      const y = padT + plotH - (Math.min(maxVal, Math.max(0, val)) / maxVal) * plotH;
      if (!started) {
        ctx.moveTo(x, y);
        started = true;
      } else {
        ctx.lineTo(x, y);
      }
    });
    ctx.stroke();

    ctx.fillStyle = "#94a3b8";
    ctx.font = "11px monospace";
    ctx.fillText(`0${unit}`, 4, padT + plotH);
    ctx.fillText(`${Math.round(maxVal)}${unit}`, 4, padT + 10);
  }

  // History
  async function loadHistory() {
    try {
      const data = await apiJson("/api/sessions");
      const sessions = data.sessions || [];
      const corrupted = data.corrupted_sessions || [];

      const corruptedBanner = $("corruptedSessionsNotice");
      if (corrupted.length > 0) {
        corruptedBanner.classList.remove("hidden");
        corruptedBanner.textContent =
          `Skipped ${corrupted.length} corrupted session folder(s): ` +
          corrupted.map((c) => `${c.session_id} (${c.error})`).join("; ");
      } else {
        corruptedBanner.classList.add("hidden");
        corruptedBanner.textContent = "";
      }

      if (sessions.length === 0) {
        $("historyList").innerHTML = `<div class="empty-msg">No saved sessions yet.</div>`;
        return;
      }
      $("historyList").innerHTML = `
        <table>
          <thead>
            <tr>
              <th>Session ID</th>
              <th>Start (UTC)</th>
              <th>Duration</th>
              <th>Blinks / Yawns / Nods</th>
              <th>Mode</th>
              <th>Actions</th>
            </tr>
          </thead>
          <tbody>
            ${sessions
              .map(
                (s) => `
                  <tr>
                    <td class="mono">${s.session_id}</td>
                    <td class="mono">${(s.start_time_utc || "").slice(0, 19).replace("T", " ")}</td>
                    <td class="mono">${fmtTimer((s.total_duration_ms || 0) / 1000)}</td>
                    <td class="mono">${s.total_blinks ?? 0} / ${s.possible_yawns ?? 0} / ${s.head_nods ?? 0}</td>
                    <td>${s.inference_mode || "RULE_BASED"}</td>
                    <td>
                      <div class="btn-group">
                        <button class="btn btn-primary btn-open-session" data-sid="${s.session_id}">Open</button>
                        <button type="button" class="btn btn-secondary btn-export-session" data-url="/api/sessions/${encodeURIComponent(s.session_id)}/export/csv" data-name="${s.session_id}_timeline.csv">CSV</button>
                        <button type="button" class="btn btn-secondary btn-export-session" data-url="/api/sessions/${encodeURIComponent(s.session_id)}/export/json" data-name="${s.session_id}_report.json">JSON</button>
                      </div>
                    </td>
                  </tr>
                `
              )
              .join("")}
          </tbody>
        </table>
      `;

      document.querySelectorAll(".btn-open-session").forEach((btn) => {
        btn.addEventListener("click", async () => {
          try {
            const detail = await apiJson(`/api/sessions/${encodeURIComponent(btn.dataset.sid)}`);
            lastLoadedSession = detail;
            renderAnalytics(detail);
            document.querySelector('.nav-btn[data-tab="analytics"]').click();
          } catch (err) {
            showBanner(`Could not open session: ${err.message}`, false);
          }
        });
      });

      document.querySelectorAll(".btn-export-session").forEach((btn) => {
        btn.addEventListener("click", () => {
          downloadExport(btn.dataset.url, btn.dataset.name);
        });
      });
    } catch (err) {
      $("historyList").innerHTML = `<div class="empty-msg">Failed to load history: ${err.message}</div>`;
    }
  }

  // Settings
  async function loadSettings() {
    try {
      const s = await apiJson("/api/settings");
      $("setCameraIndex").value = s.camera_index;
      $("quickCameraIndex").value = s.camera_index;
      $("setSessionsDir").textContent = s.sessions_dir;
      $("setMlEnabled").disabled = !s.ml_available;
      $("setMlEnabled").checked = Boolean(s.ml_enabled);
      $("setMlStatus").textContent = s.ml_status_message;

      const sel = $("setMlModel");
      if (s.ml_available && s.available_ml_models.length) {
        sel.classList.remove("hidden");
        sel.innerHTML = s.available_ml_models
          .map((m) => `<option value="${m}" ${m === s.selected_ml_model ? "selected" : ""}>${m}</option>`)
          .join("");
      } else {
        sel.classList.add("hidden");
      }

      const cal = s.calibration;
      $("calibCardBody").innerHTML = cal.loaded
        ? `
            <p><strong>Status:</strong> ${cal.message}</p>
            <p class="mono">EAR=${cal.baseline.ear} | MAR=${cal.baseline.mar} | Pitch=${cal.baseline.pitch}°</p>
            <p class="field-hint">File: ${cal.path}</p>
          `
        : `
            <p><strong>Status:</strong> ${cal.message}</p>
            <p class="field-hint">Run <code>python scripts/test_phase2_features.py</code> to record a baseline.</p>
          `;
      $("thresholdsLockedNote").textContent = s.thresholds_locked_notice;
      if (s.audio) {
        renderAudioStatus(s.audio);
      }
    } catch (_) {
      // ignore
    }
  }

  // Init
  loadSettings();
  loadHistory();
  pollState();
  setInterval(pollState, 350);
})();
