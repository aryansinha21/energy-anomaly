/* =========================================================
   ENERGYGUARD — app.js
   Smart Energy Anomaly Detection Engine (FastAPI Backend)
   ========================================================= */

'use strict';

/* ─── CHART.JS SETUP ─────────────────────────────── */
Chart.register(ChartAnnotation);

const CTX_MAIN = document.getElementById('main-chart').getContext('2d');
const CTX_DIST = document.getElementById('dist-chart').getContext('2d');

/* ─── STATE ──────────────────────────────────────── */
let state = {
  rawData:    [],   // { ts: Date, value: number, _flagged: bool }[]
  anomalies:  [],
  stats:      null,
  method:     'rolling_zscore',
  sensitivity: 0.05, 
  windowHours: 168,
  profile:     'residential',
  isLive:      false,
  liveTimer:   null,
  liveCount:   0,
};

let mainChart = null;
let distChart = null;

/* ─── UTILITY ────────────────────────────────────── */
const $ = id => document.getElementById(id);
const fmt = (n, d = 1) => n.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtDate = d => d.toLocaleString('en-IN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });

/* ─── API CALLS ──────────────────────────────────── */

async function loadData(profile = state.profile) {
  state.profile = profile;
  
  $('upload-progress').style.display = 'block';
  $('progress-label').textContent = `Generating ${profile} data...`;
  
  try {
    const res = await fetch(`/api/generate?profile=${profile}&windowHours=${state.windowHours}`);
    if (!res.ok) throw new Error("Server error");
    const json = await res.json();
    
    state.rawData = json.data.map(d => ({ ts: new Date(d.ts), value: d.value, isInjected: d.isInjected }));
    
    await runDetection();
    
    $('upload-section').style.display = 'none';
    $('dashboard').style.display = 'block';
    showToast(`Loaded ${profile} dataset`, 'success');
  } catch (err) {
    showToast('Failed to load data from backend', 'error');
    console.error(err);
  } finally {
    $('upload-progress').style.display = 'none';
  }
}

async function runDetection() {
  if (state.rawData.length === 0) return;
  
  const reqBody = {
    data: state.rawData.map(d => ({ ts: d.ts.toISOString(), value: d.value, isInjected: d.isInjected })),
    method: state.method,
    sensitivity: state.sensitivity,
    window: state.windowHours,
    profile: state.profile
  };
  
  try {
    const res = await fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(reqBody)
    });
    if (!res.ok) throw new Error("Detection failed");
    const json = await res.json();
    
    updateStateWithResults(json);
  } catch (err) {
    showToast('Anomaly detection failed', 'error');
    console.error(err);
  }
}

async function handleFileUpload(file) {
  $('upload-progress').style.display = 'block';
  $('progress-label').textContent = 'Uploading and analyzing...';
  
  const formData = new FormData();
  formData.append('file', file);
  formData.append('method', state.method);
  formData.append('sensitivity', state.sensitivity);
  formData.append('window', state.windowHours);
  
  try {
    const res = await fetch('/api/upload', { method: 'POST', body: formData });
    if (!res.ok) {
        const errText = await res.text();
        throw new Error(errText);
    }
    const json = await res.json();
    
    state.profile = "unknown";
    updateStateWithResults(json);
    
    $('upload-section').style.display = 'none';
    $('dashboard').style.display = 'block';
    showToast('File analyzed successfully', 'success');
  } catch (err) {
    showToast(`Upload failed: ${err.message}`, 'error');
  } finally {
    $('upload-progress').style.display = 'none';
  }
}

function updateStateWithResults(json) {
    state.rawData = json.data.map(d => ({ ...d, ts: new Date(d.ts) }));
    state.anomalies = json.anomalies.map(d => ({ ...d, ts: new Date(d.ts) }));
    state.stats = json.stats;
    
    updateKPIs(state.rawData, state.anomalies);
    renderMainChart(state.rawData, state.stats);
    renderDistChart(state.rawData, state.stats);
    updateAnomalyTable(state.anomalies);
    updateStats(state.stats, state.rawData);
}

/* ─── HISTOGRAM BINS ─────────────────────────────── */
function computeHistogram(values, bins = 20) {
  if (values.length === 0) return { labels: [], counts: [] };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const w   = (max - min) / bins || 1;
  const counts = Array(bins).fill(0);
  const labels = [];
  for (let i = 0; i < bins; i++) labels.push((min + i * w + w / 2).toFixed(1));
  for (const v of values) {
    let b = Math.floor((v - min) / w);
    if (b >= bins) b = bins - 1;
    if (b < 0) b = 0;
    counts[b]++;
  }
  return { labels, counts };
}

/* ─── CHART RENDERING ────────────────────────────── */
const CHART_COLORS = {
  normal:    'rgba(56, 189, 248, 0.85)',
  anomaly:   'rgba(244, 63, 94, 1)',
  lineNormal:'rgba(56, 189, 248, 0.6)',
  fill:      'rgba(56, 189, 248, 0.05)',
  threshold: 'rgba(245, 158, 11, 0.7)',
  grid:      'rgba(99, 132, 255, 0.07)',
  tick:      '#4a5a7a',
};

function renderMainChart(data, stats) {
  const labels  = data.map(d => fmtDate(d.ts));
  const values  = data.map(d => d.value);

  // Point styles
  const pointColors = data.map(d => d._flagged ? CHART_COLORS.anomaly : CHART_COLORS.normal);
  const pointSizes  = data.map(d => d._flagged ? 7 : 3);
  const pointBorder = data.map(d => d._flagged ? 'rgba(244,63,94,0.4)' : 'transparent');

  // We don't have direct threshold lines for all methods from backend, 
  // but we can draw the simple z-score equivalent ones for reference
  // 0.01 sensitivity -> ~3 sigma, 0.25 -> ~1 sigma
  const sigma = 3.5 - (state.sensitivity - 0.01) * (2.0 / 0.24); 
  const upperThreshold = stats.mean + sigma * stats.std;

  if (mainChart) mainChart.destroy();

  mainChart = new Chart(CTX_MAIN, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Energy (kW)',
          data: values,
          borderColor: CHART_COLORS.lineNormal,
          borderWidth: 1.5,
          fill: { target: 'origin', above: CHART_COLORS.fill },
          pointBackgroundColor: pointColors,
          pointBorderColor: pointBorder,
          pointBorderWidth: 2,
          pointRadius: pointSizes,
          pointHoverRadius: data.map(d => d._flagged ? 10 : 5),
          tension: 0.35,
          segment: {
            borderColor: ctx => {
              const d = data[ctx.p1DataIndex];
              return d && d._flagged ? 'rgba(244,63,94,0.5)' : CHART_COLORS.lineNormal;
            },
          },
        },
        {
          label: 'Reference Threshold',
          data: Array(values.length).fill(upperThreshold),
          borderColor: CHART_COLORS.threshold,
          borderWidth: 1,
          borderDash: [6, 4],
          pointRadius: 0,
          fill: false,
          tension: 0,
        },
        {
          label: 'Mean',
          data: Array(values.length).fill(stats.mean),
          borderColor: 'rgba(99,102,241,0.4)',
          borderWidth: 1,
          borderDash: [3, 3],
          pointRadius: 0,
          fill: false,
          tension: 0,
        },
      ],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 600, easing: 'easeOutQuart' },
      interaction: { mode: 'index', intersect: false },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(13,21,38,0.95)',
          borderColor: 'rgba(99,132,255,0.2)',
          borderWidth: 1,
          padding: 12,
          titleColor: '#e8edf7',
          bodyColor: '#8899bb',
          titleFont: { family: 'Inter', weight: '700', size: 12 },
          bodyFont: { family: 'JetBrains Mono', size: 11 },
          callbacks: {
            title: items => items[0].label,
            label: item => {
              if (item.datasetIndex === 0) {
                const d = data[item.dataIndex];
                const flag = d._flagged ? ' ⚠ ANOMALY' : '';
                return ` ${item.parsed.y.toFixed(2)} kW${flag}`;
              }
              return ` ${item.dataset.label}: ${item.parsed.y.toFixed(2)} kW`;
            },
          },
        },
      },
      scales: {
        x: {
          ticks: {
            color: CHART_COLORS.tick,
            font: { family: 'Inter', size: 10 },
            maxTicksLimit: 12,
            maxRotation: 0,
          },
          grid: { color: CHART_COLORS.grid, drawBorder: false },
        },
        y: {
          ticks: {
            color: CHART_COLORS.tick,
            font: { family: 'JetBrains Mono', size: 10 },
            callback: v => v.toFixed(0) + ' kW',
          },
          grid: { color: CHART_COLORS.grid, drawBorder: false },
        },
      },
    },
  });
}

function renderDistChart(data, stats) {
  const values = data.map(d => d.value);
  const { labels, counts } = computeHistogram(values, 24);

  // We color the bars based on reference z-score
  const sigma = 3.5 - (state.sensitivity - 0.01) * (2.0 / 0.24); 
  
  const barColors = labels.map(l => {
    const v = parseFloat(l);
    const z = Math.abs((v - stats.mean) / (stats.std || 1));
    if (z > sigma) return 'rgba(244,63,94,0.7)';
    if (z > sigma * 0.75) return 'rgba(245,158,11,0.6)';
    return 'rgba(99,102,241,0.55)';
  });

  if (distChart) distChart.destroy();

  distChart = new Chart(CTX_DIST, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Frequency',
        data: counts,
        backgroundColor: barColors,
        borderRadius: 3,
        borderSkipped: false,
      }],
    },
    options: {
      responsive: true,
      maintainAspectRatio: false,
      animation: { duration: 500 },
      plugins: {
        legend: { display: false },
        tooltip: {
          backgroundColor: 'rgba(13,21,38,0.95)',
          borderColor: 'rgba(99,132,255,0.2)',
          borderWidth: 1,
          padding: 10,
          bodyColor: '#8899bb',
          callbacks: {
            title: i => `~${parseFloat(i[0].label).toFixed(1)} kW`,
            label: i => ` Count: ${i.parsed.y}`,
          },
        },
      },
      scales: {
        x: {
          ticks: { color: CHART_COLORS.tick, font: { size: 9 }, maxTicksLimit: 8 },
          grid: { color: CHART_COLORS.grid },
        },
        y: {
          ticks: { color: CHART_COLORS.tick, font: { size: 10 } },
          grid: { color: CHART_COLORS.grid },
        },
      },
    },
  });
}

/* ─── KPI CARDS ─────────────────────────────────── */
function updateKPIs(data, anomalies) {
  const values  = data.map(d => d.value);
  const total   = values.reduce((a, b) => a + b, 0);
  const avg     = total / values.length || 0;
  const peak    = values.length ? Math.max(...values) : 0;

  animateValue($('kpi-val-total'),     total,            ' kWh', true);
  animateValue($('kpi-val-anomalies'), anomalies.length, '',     false);
  animateValue($('kpi-val-avg'),       avg,              ' kW',  true);
  animateValue($('kpi-val-peak'),      peak,             ' kW',  true);

  $('anomaly-count-badge').textContent = `${anomalies.length} found`;

  const anomPct = data.length ? anomalies.length / data.length : 0;
  $('kpi-val-anomalies').style.color = anomPct > 0.1
    ? 'var(--accent-red)'
    : anomPct > 0.05 ? 'var(--accent-orange)' : 'var(--text-primary)';
    
  $('kpi-val-model').textContent = $('select-method').options[$('select-method').selectedIndex].text;
}

function animateValue(el, target, unit, isFloat) {
  if (!el) return;
  const start = parseFloat(el.dataset.val || 0);
  el.dataset.val = target;
  const dur = 800;
  const t0  = performance.now();
  const tick = now => {
    const p = Math.min((now - t0) / dur, 1);
    const eased = 1 - Math.pow(1 - p, 3);
    const cur = start + (target - start) * eased;
    el.textContent = isFloat ? fmt(cur) : Math.round(cur).toLocaleString('en-IN');
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ─── STATS PANEL ───────────────────────────────── */
function updateStats(stats, data) {
  const grid = $('stats-grid');
  
  const sigma = 3.5 - (state.sensitivity - 0.01) * (2.0 / 0.24); 
  
  const items = [
    { name: 'Mean',     val: stats.mean.toFixed(2),   unit: 'kW' },
    { name: 'Std Dev',  val: stats.std.toFixed(2),    unit: 'σ' },
    { name: 'Median',   val: stats.median.toFixed(2), unit: 'kW' },
    { name: 'Q1',       val: stats.q1.toFixed(2),     unit: 'kW' },
    { name: 'Q3',       val: stats.q3.toFixed(2),     unit: 'kW' },
    { name: 'IQR',      val: stats.iqr.toFixed(2),    unit: 'kW' },
    { name: 'Min',      val: stats.min.toFixed(2),    unit: 'kW' },
    { name: 'Max',      val: stats.max.toFixed(2),    unit: 'kW' },
    { name: 'Readings', val: data.length,              unit: 'pts' },
    { name: 'Upper Ref',val: (stats.mean + sigma * stats.std).toFixed(2), unit: 'kW' },
    { name: 'Lower Ref',val: Math.max(0, stats.mean - sigma * stats.std).toFixed(2), unit: 'kW' },
    { name: 'Anom Rate',val: data.length ? ((state.anomalies.length / data.length) * 100).toFixed(1) : 0, unit: '%' },
  ];

  grid.innerHTML = items.map(it => `
    <div class="stat-item animate-in">
      <p class="stat-name">${it.name}</p>
      <p class="stat-val">${it.val}</p>
      <p class="stat-unit">${it.unit}</p>
    </div>
  `).join('');
}

/* ─── ANOMALY TABLE ─────────────────────────────── */
function updateAnomalyTable(anomalies) {
  const tbody = $('anomaly-tbody');
  if (anomalies.length === 0) {
    tbody.innerHTML = '<tr><td colspan="6" class="table-empty">No anomalies detected. Try adjusting sensitivity.</td></tr>';
    return;
  }
  tbody.innerHTML = anomalies.map(a => `
    <tr class="animate-in">
      <td>${fmtDate(a.ts)}</td>
      <td>${a.value.toFixed(2)} kW</td>
      <td>${(a.zScore || 0).toFixed(2)}</td>
      <td><span class="severity severity--${a.severity}">${a.severity}</span></td>
      <td><span class="anom-type anom-type--${a.type}">${a.type}</span></td>
      <td style="white-space: normal; min-width: 250px;">${a.cause || 'Unknown'}</td>
    </tr>
  `).join('');
}

/* ─── LIVE FEED SIMULATION ───────────────────────── */
function startLiveFeed() {
  if (state.isLive) return;
  state.isLive = true;
  state.liveCount = 0;

  $('live-badge').classList.add('is-live');
  $('live-label').textContent = 'LIVE';
  $('btn-live-toggle').innerHTML = `
    <svg viewBox="0 0 20 20" fill="currentColor" style="width:16px;height:16px">
      <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM7 8a1 1 0 012 0v4a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v4a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd"/>
    </svg>
    Stop Live Feed
  `;
  $('btn-live-toggle').classList.remove('btn-primary');
  $('btn-live-toggle').classList.add('btn-danger');

  showToast('Live feed started — streaming new readings', 'info');

  const MAX_LIVE = 120;
  state.liveTimer = setInterval(async () => {
    // Generate one point locally for simplicity, then run detection on backend
    const now = new Date();
    const last = state.rawData[state.rawData.length - 1];
    const prev = last ? last.value : 50;
    
    const noise = (Math.random() - 0.5) * 10;
    const spike = Math.random() < 0.05 ? (Math.random() * 60 + 30) * (Math.random() < 0.5 ? 1 : -1) : 0;
    let value = Math.max(2, prev * 0.9 + noise + spike);
    value = +value.toFixed(2);

    state.rawData.push({ ts: now, value, isInjected: spike !== 0 });
    if (state.rawData.length > state.windowHours + MAX_LIVE) {
      state.rawData.shift();
    }

    state.liveCount++;
    // Use background task to not block
    runDetection();
  }, 3000);
}

function stopLiveFeed() {
  if (!state.isLive) return;
  state.isLive = false;
  clearInterval(state.liveTimer);

  $('live-badge').classList.remove('is-live');
  $('live-label').textContent = 'OFFLINE';
  $('btn-live-toggle').innerHTML = `
    <svg viewBox="0 0 20 20" fill="currentColor" style="width:16px;height:16px">
      <path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zM9.555 7.168A1 1 0 008 8v4a1 1 0 001.555.832l3-2a1 1 0 000-1.664l-3-2z" clip-rule="evenodd"/>
    </svg>
    Start Live Feed
  `;
  $('btn-live-toggle').classList.remove('btn-danger');
  $('btn-live-toggle').classList.add('btn-primary');

  showToast(`Live feed stopped`, 'info');
}

/* ─── CSV EXPORT ─────────────────────────────────── */
function exportCSV() {
  if (state.anomalies.length === 0) {
    showToast('No anomalies to export', 'error');
    return;
  }

  const header = 'Timestamp,Value (kW),ML Score,Severity,Type,Probable Cause\n';
  const rows = state.anomalies.map(a =>
    `"${fmtDate(a.ts)}",${a.value},${(a.zScore||0).toFixed(4)},${a.severity},${a.type},"${a.cause || ''}"`
  ).join('\n');

  const blob = new Blob([header + rows], { type: 'text/csv' });
  const url  = URL.createObjectURL(blob);
  const a    = document.createElement('a');
  a.href = url;
  a.download = `energy-anomaly-report-${new Date().toISOString().slice(0,10)}.csv`;
  a.click();
  URL.revokeObjectURL(url);

  showToast(`Exported ${state.anomalies.length} anomalies to CSV`, 'success');
}

/* ─── TOAST ──────────────────────────────────────── */
const TOAST_ICONS = {
  success: `<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/></svg>`,
  error:   `<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clip-rule="evenodd"/></svg>`,
  info:    `<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/></svg>`,
};

function showToast(msg, type = 'info') {
  const container = $('toast-container');
  const el = document.createElement('div');
  el.className = `toast toast--${type}`;
  el.innerHTML = `${TOAST_ICONS[type]}<span>${msg}</span>`;
  container.appendChild(el);

  setTimeout(() => {
    el.classList.add('toast-fade-out');
    setTimeout(() => el.remove(), 400);
  }, 3500);
}

/* ─── EVENT LISTENERS ────────────────────────────── */

// File Upload Handlers
const uploadZone = $('upload-zone');
const fileInput = $('file-input');

uploadZone.addEventListener('dragover', e => { e.preventDefault(); uploadZone.classList.add('drag-over'); });
uploadZone.addEventListener('dragleave', () => uploadZone.classList.remove('drag-over'));
uploadZone.addEventListener('drop', e => {
  e.preventDefault();
  uploadZone.classList.remove('drag-over');
  if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
});
fileInput.addEventListener('change', e => {
  if (e.target.files.length) handleFileUpload(e.target.files[0]);
});
$('btn-browse').addEventListener('click', () => fileInput.click());

// Demo Buttons
$('demo-residential').addEventListener('click', () => loadData('residential'));
$('demo-industrial').addEventListener('click', () => loadData('industrial'));
$('demo-office').addEventListener('click', () => loadData('office'));

// Controls
$('btn-clear-data').addEventListener('click', () => {
    if (state.isLive) stopLiveFeed();
    $('dashboard').style.display = 'none';
    $('upload-section').style.display = 'block';
});

$('btn-live-toggle').addEventListener('click', () => {
  state.isLive ? stopLiveFeed() : startLiveFeed();
});

$('btn-run-ml').addEventListener('click', () => {
  runDetection();
});

$('btn-export').addEventListener('click', exportCSV);

$('select-method').addEventListener('change', e => {
  state.method = e.target.value;
  runDetection();
  showToast(`Detection method: ${e.target.options[e.target.selectedIndex].text}`, 'info');
});

$('slider-window').addEventListener('change', e => {
  state.windowHours = parseInt(e.target.value);
  $('window-val').textContent = `${state.windowHours} pts`;
  if (state.isLive) stopLiveFeed();
  if (state.profile !== 'unknown') {
      loadData(state.profile);
  }
});

$('slider-window').addEventListener('input', e => {
  $('window-val').textContent = `${e.target.value} pts`;
});

$('slider-sensitivity').addEventListener('input', e => {
  state.sensitivity = parseFloat(e.target.value);
  // mapping sensitivity to UI text
  const percent = Math.round(state.sensitivity * 100);
  $('sensitivity-val').textContent = `${percent}%`;
});

$('slider-sensitivity').addEventListener('change', () => runDetection());

/* ─── BOOT ───────────────────────────────────────── */
document.addEventListener('DOMContentLoaded', () => {
  // Let user decide what to load initially
  $('upload-section').style.display = 'block';
  $('dashboard').style.display = 'none';
  
  // Set initial sensitivity label
  $('sensitivity-val').textContent = `${Math.round(state.sensitivity * 100)}%`;
});
