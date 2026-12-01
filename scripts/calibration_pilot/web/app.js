const $ = (id) => document.getElementById(id);

let pollTimer = null;
let wasActive = false;

function showBanner(msg, isError = false) {
  const el = $("statusBanner");
  el.textContent = msg;
  el.classList.remove("hidden", "error");
  if (isError) el.classList.add("error");
}

function hideBanner() {
  $("statusBanner").classList.add("hidden");
}

document.querySelectorAll(".nav-btn").forEach((btn) => {
  btn.addEventListener("click", () => {
    document.querySelectorAll(".nav-btn").forEach((b) => b.classList.remove("active"));
    document.querySelectorAll(".tab-panel").forEach((p) => p.classList.remove("active"));
    btn.classList.add("active");
    $(`tab-${btn.dataset.tab}`).classList.add("active");
    if (btn.dataset.tab === "inventory") {
      refreshInventory();
    }
  });
});

$("pilotStage").addEventListener("change", () => {
  const isB = $("pilotStage").value === "stage_b_main";
  $("stageBWarning").classList.toggle("hidden", !isB);
});

$("recordRawVideo").addEventListener("change", () => {
  const enabled = $("recordRawVideo").checked;
  $("consentWrap").classList.toggle("hidden", !enabled);
  if (!enabled) $("consentConfirmed").checked = false;
  const pill = $("privacyPill");
  pill.textContent = enabled ? "Raw Video: OPT-IN (Local Only)" : "Raw Video: OFF (Default)";
});

async function suggestIds(keepParticipant = false) {
  const pid = keepParticipant ? encodeURIComponent($("participantId").value.trim()) : "";
  const sid = keepParticipant ? encodeURIComponent($("sessionId").value.trim()) : "";
  const url = keepParticipant
    ? `/api/suggest_ids?participant_id=${pid}&session_id=${sid}`
    : "/api/suggest_ids";
  const res = await fetch(url);
  const data = await res.json();
  if (!res.ok) {
    showBanner(data.error || "Failed to suggest IDs", true);
    return;
  }
  if (!keepParticipant) {
    $("participantId").value = data.next_new_participant_id;
    const res2 = await fetch(`/api/suggest_ids?participant_id=${encodeURIComponent(data.next_new_participant_id)}`);
    const data2 = await res2.json();
    $("sessionId").value = data2.next_session_id;
    $("recordingId").value = data2.next_recording_id;
  } else {
    $("recordingId").value = data.next_recording_id;
  }
}

$("btnSuggestIds").addEventListener("click", () => suggestIds(false));

$("btnStart").addEventListener("click", async () => {
  hideBanner();
  const payload = {
    participant_id: $("participantId").value.trim(),
    session_id: $("sessionId").value.trim(),
    recording_id: $("recordingId").value.trim(),
    pilot_stage: $("pilotStage").value,
    capture_condition: $("captureCondition").value,
    target_duration_sec: Number($("targetDuration").value || 30),
    camera_setup_id: $("cameraSetupId").value.trim(),
    camera_position_tag: $("cameraPosition").value,
    lighting_condition: $("lightingCondition").value,
    glasses_worn: $("glassesWorn").value,
    camera_index: Number($("cameraIndex").value || 0),
    setup_notes: $("setupNotes").value.trim(),
    stage_b_review_acknowledged: $("stageBAck").checked,
    record_raw_video: $("recordRawVideo").checked,
    consent_confirmed: $("consentConfirmed").checked,
  };

  const res = await fetch("/api/start", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify(payload),
  });
  const data = await res.json();
  if (!res.ok) {
    showBanner(data.error || "Could not start recording", true);
    await refreshInventory();
    return;
  }
  showBanner(`Recording started for ${data.unique_recording_key}. Follow comfortable neutral gaze instructions.`);
  $("videoStream").src = `/api/stream?ts=${Date.now()}`;
  $("videoStream").classList.remove("hidden");
  $("videoPlaceholder").classList.add("hidden");
  await pollState();
});

$("btnStop").addEventListener("click", async () => {
  const res = await fetch("/api/stop", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ abort: false }),
  });
  if (res.ok) {
    showBanner("Recording stopped cleanly and saved.");
    await pollState();
  }
});

$("btnReanalyze").addEventListener("click", async () => {
  const res = await fetch("/api/analyze", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ reanalyze_all: true }),
  });
  if (res.ok) {
    showBanner("Exploratory corpus analysis refreshed.");
    await refreshInventory();
  }
});

function renderCompletedBox(bundle) {
  const box = $("lastResultBox");
  if (!bundle || !bundle.quality_report) {
    box.classList.add("hidden");
    return;
  }
  const rep = bundle.quality_report;
  const rec = rep.recording;
  const cov = rep.validity_and_coverage;
  const ear = rep.distributions_exploratory.ear;
  const ts = rep.timestamp_continuity;
  const flags = (rep.exploratory_flags || []).join(" | ") || "None";

  box.innerHTML = `
    <strong>Last Saved Recording:</strong> <code>${rec.unique_recording_key}</code>
    &bull; Status: <strong>${rec.capture_status}</strong>
    &bull; Observed: ${rec.observed_duration_sec}s
    &bull; Valid: ${cov.valid_measurement_pct}% (${cov.valid_measurement_count}/${cov.valid_timestamp_count})
    &bull; Face Cov: ${cov.face_tracking_coverage_pct}%
    &bull; EAR Median (IQR): ${ear.median ?? "N/A"} (${ear.iqr ?? "N/A"})
    &bull; Timestamp Anomalies: ${ts.anomaly_counts.total}
    <br/><span style="color:#94a3b8;">Exploratory Notes: ${flags}</span>
  `;
  box.classList.remove("hidden");
}

async function pollState() {
  try {
    const res = await fetch("/api/state");
    const snap = await res.json();

    $("consentStatement").textContent = snap.consent_statement || "";
    const listEl = $("instructionsList");
    if (listEl.children.length === 0 && Array.isArray(snap.instructions)) {
      snap.instructions.forEach((line) => {
        const li = document.createElement("li");
        li.textContent = line;
        listEl.appendChild(li);
      });
    }

    const active = snap.status === "CAPTURING" || snap.status === "STARTING";
    $("btnStart").disabled = active;
    $("btnStop").disabled = !active;
    $("captureStateChip").textContent = snap.status;

    if (!active && wasActive) {
      $("videoStream").classList.add("hidden");
      $("videoStream").src = "";
      $("videoPlaceholder").classList.remove("hidden");
      await suggestIds(true);
      await refreshInventory();
    }
    wasActive = active;

    $("elapsedText").textContent = `${Number(snap.elapsed_sec || 0).toFixed(1)}s / ${Number(snap.target_duration_sec || 30).toFixed(1)}s`;
    $("validCountText").textContent = `${snap.valid_measurement_count || 0} / ${snap.total_observations || 0}`;
    $("fpsText").textContent = Number(snap.fps || 0).toFixed(1);
    $("progressFill").style.width = `${Math.round(Number(snap.time_progress_ratio || 0) * 100)}%`;

    $("mFace").textContent = snap.face_detected === null ? "N/A" : (snap.face_detected ? `Detected (${snap.num_faces})` : "Missing");
    $("mQuality").textContent = snap.tracking_quality || "idle";
    $("mEar").textContent = snap.ear != null ? Number(snap.ear).toFixed(4) : "--";
    $("mLrEar").textContent = `${snap.left_ear != null ? Number(snap.left_ear).toFixed(3) : "--"} / ${snap.right_ear != null ? Number(snap.right_ear).toFixed(3) : "--"}`;
    $("mMar").textContent = snap.mar != null ? Number(snap.mar).toFixed(4) : "--";
    $("mPose").textContent = snap.pitch != null ? `${snap.pitch}/${snap.yaw}/${snap.roll}` : "--";

    if (snap.last_error && !active) {
      showBanner(`Capture error: ${snap.last_error}`, true);
    }
    renderCompletedBox(snap.last_completed_recording);
  } catch (err) {
    // Ignore transient polling interruptions
  }
}

async function deleteRawVideo(pid, sid, rid) {
  const res = await fetch("/api/raw_video/delete", {
    method: "POST",
    headers: { "Content-Type": "application/json" },
    body: JSON.stringify({ participant_id: pid, session_id: sid, recording_id: rid }),
  });
  if (res.ok) {
    showBanner(`Deleted raw video for ${pid}/${sid}/${rid}. Derived metrics preserved.`);
    await refreshInventory();
  }
}
window.deleteRawVideo = deleteRawVideo;

async function refreshInventory() {
  const res = await fetch("/api/recordings");
  if (!res.ok) return;
  const data = await res.json();
  const counts = data.corpus_summary.counts;
  const stA = counts.by_stage.stage_a_technical;
  const stB = counts.by_stage.stage_b_main;

  $("stageSummaryGrid").innerHTML = `
    <div class="stage-card"><span>Independent Participants</span><strong>${counts.independent_participant_count}</strong></div>
    <div class="stage-card"><span>Total Recordings (Repeats)</span><strong>${counts.total_recordings} (${counts.repeat_recordings_count} repeats)</strong></div>
    <div class="stage-card"><span>Stage A Target (3–5 N)</span><strong>${stA.current_independent_participants} / 3–5</strong></div>
    <div class="stage-card"><span>Stage B (25–30+ N)</span><strong>${stB.current_independent_participants} (${stB.gate_status})</strong></div>
  `;

  const tbody = $("recordingsBody");
  tbody.innerHTML = "";
  (data.recordings || []).forEach((r) => {
    const q = r.quality_summary || {};
    const cov = q.validity_and_coverage || {};
    const ear = ((q.distributions_exploratory || {}).ear) || {};
    const rawCell = r.has_raw_video
      ? `<button class="btn btn-danger btn-sm" onclick="deleteRawVideo('${r.participant_id}','${r.session_id}','${r.recording_id}')">Delete Raw Video</button>`
      : `<span style="color:#86efac;">Derived Only</span>`;

    const tr = document.createElement("tr");
    tr.innerHTML = `
      <td class="mono">${r.unique_recording_key}</td>
      <td>${r.participant_id}</td>
      <td>${r.pilot_stage}</td>
      <td>${r.capture_condition}</td>
      <td>${r.camera_setup_id}</td>
      <td>${r.capture_status}</td>
      <td class="mono">${r.observed_duration_sec ?? 0}</td>
      <td class="mono">${cov.valid_measurement_pct ?? "N/A"}%</td>
      <td class="mono">${cov.face_tracking_coverage_pct ?? "N/A"}%</td>
      <td class="mono">${ear.median ?? "N/A"} (${ear.iqr ?? "N/A"})</td>
      <td>${rawCell}</td>
    `;
    tbody.appendChild(tr);
  });
}

(async function init() {
  await suggestIds(false);
  await pollState();
  await refreshInventory();
  pollTimer = setInterval(pollState, 350);
})();
