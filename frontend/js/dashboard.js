const $ = (id) => document.getElementById(id);
const presets = {
  numeric: "0123456789",
  lower: "abcdefghijklmnopqrstuvwxyz",
  upper: "ABCDEFGHIJKLMNOPQRSTUVWXYZ",
  alnum: "abcdefghijklmnopqrstuvwxyzABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789",
};
const historyKey = "openmp-search-lab-history-v1";
let historyItems = JSON.parse(localStorage.getItem(historyKey) || "[]");
let currentJob = null;
let suiteStopRequested = false;
let serverCpuThreads = 1;
let mlPredictTimer = null;
let charts = {};
const colors = { grid: "#252b31", tick: "#7c8792", seq: "#ffac66", par: "#69b8ff", lime: "#d1f36a" };

function saveHistory() {
  localStorage.setItem(historyKey, JSON.stringify(historyItems));
  renderHistory();
  renderCharts();
}

function updateEstimate() {
  const n = $("charset").value.length;
  const l = $("target").value.length;
  const size = n && l ? BigInt(n) ** BigInt(l) : 0n;
  $("space-estimate").textContent = `${size.toLocaleString()} candidates`;
  $("space-estimate").style.color = size > 250000000n ? "var(--red)" : "var(--lime)";
}

$("preset").addEventListener("change", () => {
  const value = $("preset").value;
  if (value !== "custom") $("charset").value = presets[value];
  updateEstimate();
  scheduleMlPredict();
});
$("charset").addEventListener("input", () => { $("preset").value = "custom"; updateEstimate(); scheduleMlPredict(); });
$("target").addEventListener("input", () => { updateEstimate(); scheduleMlPredict(); });
$("threads").addEventListener("change", scheduleMlPredict);
$("schedule").addEventListener("change", scheduleMlPredict);

async function loadSystem() {
  try {
    const response = await fetch("/api/system");
    const data = await response.json();
    serverCpuThreads = Math.max(1, Number(data.cpu_threads) || 1);
    $("cpu-count").textContent = data.cpu_threads;
    $("engine-status").textContent = data.openmp_available ? "Ready" : "Build required";
    $("engine-indicator").classList.toggle("off", !data.openmp_available);
    $("engine-detail").textContent = data.openmp_available ? "C++17 · OpenMP runtime" : `Build ${data.engine_path} with CMake`;
    $("experiment-count").textContent = historyItems.length;
    scheduleMlPredict();
  } catch {
    $("engine-status").textContent = "Offline";
    $("engine-indicator").classList.add("off");
  }
}

function fmtTime(seconds) {
  if (seconds < 0.001) return `${(seconds * 1e6).toFixed(1)} μs`;
  if (seconds < 1) return `${(seconds * 1000).toFixed(2)} ms`;
  return `${seconds.toFixed(3)} s`;
}
function fmtRate(value) {
  if (!Number.isFinite(value)) return "0";
  return value >= 1e6 ? `${(value / 1e6).toFixed(2)}M` : value >= 1e3 ? `${(value / 1e3).toFixed(1)}K` : value.toFixed(0);
}
function pickThreads() {
  const value = $("threads").value;
  return value === "max" ? serverCpuThreads : Math.min(Number(value), serverCpuThreads * 2);
}
function escapeHtml(value) {
  return value.replace(/[&<>"']/g, (c) => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", "\"": "&quot;", "'": "&#39;" })[c]);
}

function showJob(data) {
  const sequential = data.result.sequential;
  const parallel = data.result.parallel;
  $("execution-empty").hidden = true;
  $("execution-results").hidden = false;
  $("seq-time").textContent = fmtTime(sequential.seconds);
  $("par-time").textContent = fmtTime(parallel.seconds);
  $("candidate-count").textContent = `${parallel.candidates.toLocaleString()} parallel candidates checked`;
  $("active-threads").textContent = `${parallel.actual_threads} / ${parallel.configured_threads} threads participated`;
  $("progress-bar").style.width = parallel.found ? "100%" : "72%";
  $("speedup").textContent = `${data.result.speedup.toFixed(2)}×`;
  $("efficiency").textContent = `${(data.result.efficiency * 100).toFixed(1)}%`;
  $("seq-rate").textContent = fmtRate(sequential.throughput);
  $("par-rate").textContent = fmtRate(parallel.throughput);
  $("worker-list").innerHTML = parallel.work_by_thread.map((n, i) => `<span class="worker-chip">T${i} <b>${n.toLocaleString()}</b></span>`).join("");
  $("found-message").textContent = parallel.found
    ? `Cracked test password “${parallel.candidate}”. Sequential checked ${sequential.candidates.toLocaleString()} candidates; parallel checked ${parallel.candidates.toLocaleString()}.`
    : "Test password was not cracked within the bounded keyspace.";
  const mlBox = $("ml-compare-message");
  if (data.result.ml) {
    const ml = data.result.ml;
    const retrainNote = ml.retrained ? ` · Auto-retrained pipeline → Model v${ml.active_model_version}!` : "";
    mlBox.hidden = false;
    mlBox.textContent = `ML Model v${ml.model_version_used} predicted ${fmtTime(ml.predicted_par_seconds)} (${ml.predicted_speedup.toFixed(2)}×) vs actual ${fmtTime(parallel.seconds)} (${ml.actual_speedup.toFixed(2)}×)${retrainNote}`;
  } else {
    mlBox.hidden = true;
  }
  $("run-state").textContent = data.status.toUpperCase();
  loadMlStatus();
  scheduleMlPredict();
}

async function executeJob(payload) {
  const response = await fetch("/api/jobs", {
    method: "POST", headers: { "Content-Type": "application/json" }, body: JSON.stringify(payload),
  });
  const created = await response.json();
  if (!response.ok) throw new Error(created.error || "Could not start run");
  currentJob = created.id;
  try {
    while (currentJob) {
      const statusResponse = await fetch(`/api/jobs/${currentJob}`);
      const job = await statusResponse.json();
      $("run-state").textContent = job.status.toUpperCase();
      if (job.status === "completed" || job.status === "cancelled") {
        if (job.result) showJob(job);
        return job;
      }
      if (job.status === "error") throw new Error(job.error || "Experiment failed");
      await new Promise((resolve) => setTimeout(resolve, 250));
    }
    return null;
  } finally {
    currentJob = null;
  }
}

function setBusy(busy) {
  $("run-button").disabled = busy;
  $("suite-button").disabled = busy;
  $("stop-button").disabled = !busy;
}

async function run() {
  if (currentJob) return;
  $("input-error").textContent = "";
  suiteStopRequested = false;
  setBusy(true);
  $("run-state").textContent = "STARTING";
  $("run-state").classList.add("active");
  $("execution-empty").hidden = false;
  $("execution-empty").querySelector("strong").textContent = "Starting local workers…";
  $("execution-empty").querySelector("p").textContent = "The C++ OpenMP engine is running sequential and parallel brute-force cracking.";
  try {
    const job = await executeJob({
      target: $("target").value, charset: $("charset").value, threads: pickThreads(),
      schedule: $("schedule").value, repetitions: Number($("repetitions").value),
    });
    if (job?.status === "completed") record(job);
    else $("found-message").textContent = "Run cancelled.";
  } catch (error) {
    $("input-error").textContent = error.message;
  } finally {
    setBusy(false);
    $("run-state").classList.remove("active");
  }
}

async function runSuite() {
  if (currentJob) return;
  $("input-error").textContent = "";
  suiteStopRequested = false;
  setBusy(true);
  const maxRequested = Math.max(1, 2 * serverCpuThreads);
  const threadOptions = [1, 2, 4, 8].filter((count) => count <= maxRequested);
  const suiteThreads = threadOptions.includes(4) ? 4 : threadOptions[threadOptions.length - 1];
  const scenarios = [
    { name: "Space 1,000 · static", target: "999", threads: suiteThreads, schedule: "static" },
    { name: "Space 10,000 · static", target: "9999", threads: suiteThreads, schedule: "static" },
    { name: "Space 100,000 · static", target: "99999", threads: suiteThreads, schedule: "static" },
    ...threadOptions.filter((count) => count !== suiteThreads).map((threads) => ({
      name: `100,000 · ${threads} threads · static`, target: "99999", threads, schedule: "static",
    })),
    { name: `100,000 · ${suiteThreads} threads · dynamic`, target: "99999", threads: suiteThreads, schedule: "dynamic" },
  ];
  try {
    for (let i = 0; i < scenarios.length && !suiteStopRequested; i++) {
      const scenario = scenarios[i];
      $("run-state").textContent = `SUITE ${i + 1}/${scenarios.length}`;
      $("run-state").classList.add("active");
      $("execution-empty").hidden = false;
      $("execution-empty").querySelector("strong").textContent = scenario.name;
      $("execution-empty").querySelector("p").textContent = "Running three repetitions. Stop ends the current run and the suite.";
      const job = await executeJob({ ...scenario, charset: presets.numeric, repetitions: 3 });
      if (job?.status === "completed") {
        job.config.scenario = scenario.name;
        record(job);
      } else break;
    }
    $("run-state").textContent = suiteStopRequested ? "SUITE STOPPED" : "SUITE COMPLETE";
  } catch (error) {
    $("input-error").textContent = error.message;
    $("run-state").textContent = "SUITE ERROR";
  } finally {
    setBusy(false);
    $("run-state").classList.remove("active");
  }
}

async function stop() {
  suiteStopRequested = true;
  if (!currentJob) { $("stop-button").disabled = true; return; }
  $("stop-button").disabled = true;
  try { await fetch(`/api/jobs/${currentJob}/stop`, { method: "POST" }); } catch { /* status polling reports final state */ }
}

function record(data) {
  const result = data.result;
  const item = {
    id: Date.now(), date: new Date().toISOString(), scenario: data.config.scenario || "Custom run",
    length: data.config.target_length, charset: data.config.charset_size,
    threads: result.parallel.actual_threads, schedule: result.schedule, repetitions: result.repetitions,
    seq: result.sequential.seconds, par: result.parallel.seconds,
    seqMin: result.sequential.seconds_min, seqMax: result.sequential.seconds_max,
    parMin: result.parallel.seconds_min, parMax: result.parallel.seconds_max,
    speedup: result.speedup, efficiency: result.efficiency,
    seqRate: result.sequential.throughput, parRate: result.parallel.throughput,
    candidates: result.parallel.candidates,
  };
  historyItems.unshift(item);
  historyItems = historyItems.slice(0, 100);
  saveHistory();
}

function renderHistory() {
  $("experiment-count").textContent = historyItems.length;
  if (!historyItems.length) {
    $("history-body").innerHTML = '<tr><td colspan="8" class="table-empty">Your completed runs will appear here.</td></tr>';
    return;
  }
  $("history-body").innerHTML = historyItems.map((item, index) => `<tr>
    <td>#${String(index + 1).padStart(3, "0")}</td><td>${new Date(item.date).toLocaleString()}</td>
    <td>${escapeHtml(item.scenario)} · ${item.length} chars · ${item.schedule}</td><td>${item.threads}</td>
    <td>${fmtTime(item.seq)}</td><td>${fmtTime(item.par)}</td><td>${item.speedup.toFixed(2)}×</td>
    <td>${(item.efficiency * 100).toFixed(1)}%</td></tr>`).join("");
}

function chart(id, datasets, labels) {
  if (!window.Chart) return;
  const context = $(id).getContext("2d");
  if (charts[id]) charts[id].destroy();
  charts[id] = new Chart(context, {
    type: id === "time-chart" || id === "rate-chart" ? "bar" : "line",
    data: { labels, datasets },
    options: {
      responsive: true, maintainAspectRatio: false,
      plugins: { legend: { labels: { color: "#aab3bc", boxWidth: 8, font: { size: 9 } } } },
      scales: {
        x: { ticks: { color: colors.tick, font: { size: 9 } }, grid: { color: "transparent" } },
        y: { beginAtZero: true, ticks: { color: colors.tick, font: { size: 9 } }, grid: { color: colors.grid } },
      },
    },
  });
}

function renderCharts() {
  const items = [...historyItems].reverse().slice(-12);
  const labels = items.map((item) => item.scenario.length > 20 ? `${item.scenario.slice(0, 18)}…` : item.scenario);
  chart("time-chart", [
    { label: "Sequential", data: items.map((item) => item.seq), backgroundColor: colors.seq, borderRadius: 3 },
    { label: "OpenMP", data: items.map((item) => item.par), backgroundColor: colors.par, borderRadius: 3 },
  ], labels);
  chart("speed-chart", [{ label: "Speedup", data: items.map((item) => item.speedup), borderColor: colors.lime, backgroundColor: "#d1f36a18", pointBackgroundColor: colors.lime, tension: 0.28, fill: true }], labels);
  chart("eff-chart", [{ label: "Efficiency", data: items.map((item) => item.efficiency), borderColor: colors.par, backgroundColor: "#69b8ff16", pointBackgroundColor: colors.par, tension: 0.28, fill: true }], labels);
  chart("rate-chart", [
    { label: "Sequential", data: items.map((item) => item.seqRate), backgroundColor: colors.seq, borderRadius: 3 },
    { label: "OpenMP", data: items.map((item) => item.parRate), backgroundColor: colors.par, borderRadius: 3 },
  ], labels);
}

function exportCsv() {
  const rows = [["id", "datetime", "scenario", "length", "charset_size", "schedule", "threads", "repetitions",
    "sequential_avg_seconds", "sequential_min_seconds", "sequential_max_seconds", "parallel_avg_seconds",
    "parallel_min_seconds", "parallel_max_seconds", "speedup", "efficiency", "sequential_candidates_per_second",
    "parallel_candidates_per_second", "parallel_candidates"], ...historyItems.map((item, index) => [
    index + 1, item.date, item.scenario, item.length, item.charset, item.schedule, item.threads, item.repetitions,
    item.seq, item.seqMin, item.seqMax, item.par, item.parMin, item.parMax, item.speedup, item.efficiency,
    item.seqRate, item.parRate, item.candidates,
  ])];
  const csv = rows.map((row) => row.map((value) => `"${String(value).replaceAll('"', '""')}"`).join(",")).join("\r\n");
  const url = URL.createObjectURL(new Blob([csv], { type: "text/csv" }));
  const anchor = document.createElement("a");
  anchor.href = url;
  anchor.download = "openmp-experiments.csv";
  anchor.click();
  URL.revokeObjectURL(url);
}

function scheduleMlPredict() {
  clearTimeout(mlPredictTimer);
  mlPredictTimer = setTimeout(updateMlPrediction, 120);
}

async function updateMlPrediction() {
  const target = $("target").value;
  const charset = $("charset").value;
  if (!target.length || !charset.length) return;
  try {
    const response = await fetch("/api/ml/predict", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({
        target_length: target.length,
        charset_size: charset.length,
        threads: pickThreads(),
        schedule: $("schedule").value,
      }),
    });
    if (!response.ok) return;
    const p = await response.json();
    $("ml-preview-ver").textContent = `v${p.model_version}`;
    $("ml-pred-seq").textContent = fmtTime(p.predicted_seq_seconds);
    $("ml-pred-par").textContent = fmtTime(p.predicted_par_seconds);
    $("ml-pred-speedup").textContent = `${p.predicted_speedup.toFixed(2)}×`;
    $("ml-pred-threads").textContent = `${p.recommended_threads}T`;
    const badge = $("ml-risk-badge");
    badge.textContent = p.risk_level;
    badge.className = `risk-badge ${p.risk_level.toLowerCase()}`;
  } catch { /* ignore transient offline errors */ }
}

async function loadMlStatus() {
  try {
    const response = await fetch("/api/ml/status");
    if (!response.ok) return;
    const st = await response.json();
    $("ml-version").textContent = `v${st.active_version}`;
    $("ml-samples").textContent = st.total_samples.toLocaleString();
    $("ml-samples-detail").textContent = `${st.seed_samples} seed · ${st.live_samples} live runs`;
    $("ml-pending").textContent = `${st.pending_for_retrain} / ${st.auto_retrain_every}`;
    if (st.latest_metrics) {
      $("ml-trained-at").textContent = `Trained ${new Date(st.latest_metrics.trained_at).toLocaleTimeString()}`;
      $("ml-r2").textContent = `${(st.latest_metrics.par_r2 * 100).toFixed(1)}%`;
      $("ml-mae").textContent = `Speedup MAE: ${st.latest_metrics.speedup_mae.toFixed(2)}×`;
    }
    const body = $("ml-versions-body");
    if (!st.versions || !st.versions.length) {
      body.innerHTML = '<tr><td colspan="5" class="table-empty">No models trained yet.</td></tr>';
      return;
    }
    body.innerHTML = st.versions.map((v) => `<tr>
      <td>v${v.version}</td>
      <td><span class="trigger-badge ${escapeHtml(v.trigger)}">${escapeHtml(v.trigger.toUpperCase())}</span></td>
      <td>${v.sample_count} (${v.live_samples} live)</td>
      <td>${(v.par_r2 * 100).toFixed(1)}%</td>
      <td>${v.speedup_mae.toFixed(2)}×</td>
    </tr>`).join("");
  } catch { /* ignore offline errors */ }
}

async function retrainMl() {
  const btn = $("retrain-button");
  btn.disabled = true;
  btn.textContent = "Training…";
  try {
    const response = await fetch("/api/ml/retrain", { method: "POST" });
    if (response.ok) {
      await loadMlStatus();
      await updateMlPrediction();
    }
  } finally {
    btn.disabled = false;
    btn.textContent = "↻ Retrain now";
  }
}

$("run-button").addEventListener("click", run);
$("suite-button").addEventListener("click", runSuite);
$("stop-button").addEventListener("click", stop);
$("retrain-button").addEventListener("click", retrainMl);
$("export-button").addEventListener("click", exportCsv);
$("clear-button").addEventListener("click", () => { historyItems = []; saveHistory(); });
updateEstimate();
renderHistory();
renderCharts();
loadSystem();
loadMlStatus();
