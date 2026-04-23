/* =========================================================
   ENERGYGUARD — app.js
   Smart Energy Anomaly Detection Dashboard (FastAPI Backend)
   ========================================================= */

'use strict';

/* ─── STATE ──────────────────────────────────────── */
let state = {
  rawData:     [],
  anomalies:   [],
  stats:       null,
  method:      'rolling_zscore',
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
const fmt = (n, d = 1) =>
  n.toLocaleString('en-IN', { minimumFractionDigits: d, maximumFractionDigits: d });
const fmtDate = d => {
  if (!(d instanceof Date) || isNaN(d)) return '—';
  return d.toLocaleString('en-IN', { month: 'short', day: 'numeric', hour: '2-digit', minute: '2-digit' });
};

/* ═══════════════════════════════════════════════════
   API CALLS
   ═══════════════════════════════════════════════════ */

async function loadData(profile) {
  if (profile) state.profile = profile;

  $('upload-progress').style.display = 'block';
  $('progress-bar').style.width = '30%';
  $('progress-label').textContent = `Generating ${state.profile} data…`;

  try {
    const url = `/api/generate?profile=${encodeURIComponent(state.profile)}&windowHours=${state.windowHours}`;
    const res = await fetch(url);
    if (!res.ok) throw new Error(`Server ${res.status}`);
    const json = await res.json();

    $('progress-bar').style.width = '60%';
    $('progress-label').textContent = 'Running ML detection…';

    state.rawData = json.data.map(d => ({
      ts: new Date(d.ts),
      value: d.value,
      isInjected: d.isInjected || false,
    }));

    await runDetection();

    $('upload-section').style.display = 'none';
    $('dashboard').style.display = '';
    $('data-info-text').textContent =
      `${state.profile} profile — ${state.rawData.length} readings loaded`;
    showToast(`Loaded ${state.profile} dataset (${state.rawData.length} pts)`, 'success');
  } catch (err) {
    console.error(err);
    showToast('Failed to load data: ' + err.message, 'error');
  } finally {
    $('upload-progress').style.display = 'none';
    $('progress-bar').style.width = '0%';
  }
}

async function runDetection() {
  if (!state.rawData.length) return;

  const body = {
    data: state.rawData.map(d => ({
      ts: d.ts instanceof Date ? d.ts.toISOString() : d.ts,
      value: d.value,
      isInjected: d.isInjected || false,
    })),
    method: state.method,
    sensitivity: state.sensitivity,
    window: state.windowHours,
    profile: state.profile,
  };

  try {
    const res = await fetch('/api/detect', {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify(body),
    });
    if (!res.ok) throw new Error(`Detection ${res.status}`);
    const json = await res.json();
    applyResults(json);
  } catch (err) {
    console.error(err);
    showToast('Detection failed: ' + err.message, 'error');
  }
}

async function handleFileUpload(file) {
  $('upload-progress').style.display = 'block';
  $('progress-bar').style.width = '40%';
  $('progress-label').textContent = 'Uploading & analysing…';

  const fd = new FormData();
  fd.append('file', file);
  fd.append('method', state.method);
  fd.append('sensitivity', String(state.sensitivity));
  fd.append('window', String(state.windowHours));

  try {
    const res = await fetch('/api/upload', { method: 'POST', body: fd });
    if (!res.ok) throw new Error(await res.text());
    const json = await res.json();

    state.profile = 'uploaded';
    applyResults(json);

    $('upload-section').style.display = 'none';
    $('dashboard').style.display = '';
    $('data-info-text').textContent =
      `Uploaded file — ${json.data.length} readings`;
    showToast('File analysed successfully', 'success');
  } catch (err) {
    console.error(err);
    showToast('Upload failed: ' + err.message, 'error');
  } finally {
    $('upload-progress').style.display = 'none';
    $('progress-bar').style.width = '0%';
  }
}

/* ─── Apply backend results to UI ────────────────── */
function applyResults(json) {
  state.rawData   = json.data.map(d => ({ ...d, ts: new Date(d.ts) }));
  state.anomalies = json.anomalies.map(d => ({ ...d, ts: new Date(d.ts) }));
  state.stats     = json.stats;

  updateKPIs(state.rawData, state.anomalies);
  renderMainChart(state.rawData, state.stats);
  renderDistChart(state.rawData, state.stats);
  updateAnomalyTable(state.anomalies);
  updateStats(state.stats, state.rawData);
}

/* ═══════════════════════════════════════════════════
   HISTOGRAM
   ═══════════════════════════════════════════════════ */
function computeHistogram(values, bins = 20) {
  if (!values.length) return { labels: [], counts: [] };
  const min = Math.min(...values);
  const max = Math.max(...values);
  const w = (max - min) / bins || 1;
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

/* ═══════════════════════════════════════════════════
   CHART RENDERING
   ═══════════════════════════════════════════════════ */
const C = {
  normal:   'rgba(56,189,248,0.85)',
  anomaly:  'rgba(244,63,94,1)',
  line:     'rgba(56,189,248,0.6)',
  fill:     'rgba(56,189,248,0.05)',
  thresh:   'rgba(245,158,11,0.7)',
  grid:     'rgba(99,132,255,0.07)',
  tick:     '#4a5a7a',
};

function sigmaFromSensitivity() {
  return 3.5 - (state.sensitivity - 0.01) * (2.0 / 0.24);
}

function renderMainChart(data, stats) {
  const labels = data.map(d => fmtDate(d.ts));
  const values = data.map(d => d.value);
  const sigma = sigmaFromSensitivity();
  const upper = stats.mean + sigma * stats.std;

  if (mainChart) mainChart.destroy();

  const ctx = document.getElementById('main-chart').getContext('2d');
  mainChart = new Chart(ctx, {
    type: 'line',
    data: {
      labels,
      datasets: [
        {
          label: 'Energy (kW)',
          data: values,
          borderColor: C.line,
          borderWidth: 1.5,
          fill: { target: 'origin', above: C.fill },
          pointBackgroundColor: data.map(d => d._flagged ? C.anomaly : C.normal),
          pointBorderColor: data.map(d => d._flagged ? 'rgba(244,63,94,0.4)' : 'transparent'),
          pointBorderWidth: 2,
          pointRadius: data.map(d => d._flagged ? 7 : 2),
          pointHoverRadius: data.map(d => d._flagged ? 10 : 5),
          tension: 0.35,
          segment: {
            borderColor: ctx => {
              const d = data[ctx.p1DataIndex];
              return d && d._flagged ? 'rgba(244,63,94,0.5)' : C.line;
            },
          },
        },
        {
          label: 'Threshold',
          data: Array(values.length).fill(upper),
          borderColor: C.thresh,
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
                const flag = d && d._flagged ? ' ⚠ ANOMALY' : '';
                return ` ${item.parsed.y.toFixed(2)} kW${flag}`;
              }
              return ` ${item.dataset.label}: ${item.parsed.y.toFixed(2)} kW`;
            },
          },
        },
      },
      scales: {
        x: {
          ticks: { color: C.tick, font: { family: 'Inter', size: 10 }, maxTicksLimit: 12, maxRotation: 0 },
          grid: { color: C.grid },
        },
        y: {
          ticks: { color: C.tick, font: { family: 'JetBrains Mono', size: 10 }, callback: v => v.toFixed(0) + ' kW' },
          grid: { color: C.grid },
        },
      },
    },
  });
}

function renderDistChart(data, stats) {
  const values = data.map(d => d.value);
  const { labels, counts } = computeHistogram(values, 24);
  const sigma = sigmaFromSensitivity();

  const colors = labels.map(l => {
    const z = Math.abs((parseFloat(l) - stats.mean) / (stats.std || 1));
    if (z > sigma) return 'rgba(244,63,94,0.7)';
    if (z > sigma * 0.75) return 'rgba(245,158,11,0.6)';
    return 'rgba(99,102,241,0.55)';
  });

  if (distChart) distChart.destroy();

  const ctx = document.getElementById('dist-chart').getContext('2d');
  distChart = new Chart(ctx, {
    type: 'bar',
    data: {
      labels,
      datasets: [{
        label: 'Frequency',
        data: counts,
        backgroundColor: colors,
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
        x: { ticks: { color: C.tick, font: { size: 9 }, maxTicksLimit: 8 }, grid: { color: C.grid } },
        y: { ticks: { color: C.tick, font: { size: 10 } }, grid: { color: C.grid } },
      },
    },
  });
}

/* ═══════════════════════════════════════════════════
   KPI CARDS
   ═══════════════════════════════════════════════════ */
function updateKPIs(data, anomalies) {
  const vals = data.map(d => d.value);
  const total = vals.reduce((a, b) => a + b, 0);
  const avg   = vals.length ? total / vals.length : 0;
  const peak  = vals.length ? Math.max(...vals) : 0;

  animateValue($('kpi-val-total'),     total,            true);
  animateValue($('kpi-val-anomalies'), anomalies.length, false);
  animateValue($('kpi-val-avg'),       avg,              true);
  animateValue($('kpi-val-peak'),      peak,             true);

  $('anomaly-count-badge').textContent = `${anomalies.length} found`;

  const pct = data.length ? anomalies.length / data.length : 0;
  $('kpi-val-anomalies').style.color =
    pct > 0.1 ? 'var(--accent-red)' :
    pct > 0.05 ? 'var(--accent-orange)' : 'var(--text-primary)';

  $('kpi-val-model').textContent =
    $('select-method').options[$('select-method').selectedIndex].text;
}

function animateValue(el, target, isFloat) {
  if (!el) return;
  const start = parseFloat(el.dataset.val || 0);
  el.dataset.val = target;
  const dur = 700, t0 = performance.now();
  const tick = now => {
    const p = Math.min((now - t0) / dur, 1);
    const ease = 1 - Math.pow(1 - p, 3);
    const cur = start + (target - start) * ease;
    el.textContent = isFloat ? fmt(cur) : Math.round(cur).toLocaleString('en-IN');
    if (p < 1) requestAnimationFrame(tick);
  };
  requestAnimationFrame(tick);
}

/* ═══════════════════════════════════════════════════
   STATS PANEL
   ═══════════════════════════════════════════════════ */
function updateStats(stats, data) {
  const grid = $('stats-grid');
  const sigma = sigmaFromSensitivity();
  const items = [
    { n: 'Mean',      v: stats.mean.toFixed(2),   u: 'kW' },
    { n: 'Std Dev',   v: stats.std.toFixed(2),    u: 'σ' },
    { n: 'Median',    v: stats.median.toFixed(2), u: 'kW' },
    { n: 'Q1',        v: stats.q1.toFixed(2),     u: 'kW' },
    { n: 'Q3',        v: stats.q3.toFixed(2),     u: 'kW' },
    { n: 'IQR',       v: stats.iqr.toFixed(2),    u: 'kW' },
    { n: 'Min',       v: stats.min.toFixed(2),    u: 'kW' },
    { n: 'Max',       v: stats.max.toFixed(2),    u: 'kW' },
    { n: 'Readings',  v: data.length,             u: 'pts' },
    { n: 'Upper Ref', v: (stats.mean + sigma * stats.std).toFixed(2), u: 'kW' },
    { n: 'Lower Ref', v: Math.max(0, stats.mean - sigma * stats.std).toFixed(2), u: 'kW' },
    { n: 'Anom Rate', v: data.length ? ((state.anomalies.length / data.length) * 100).toFixed(1) : '0', u: '%' },
  ];
  grid.innerHTML = items.map(i => `
    <div class="stat-item animate-in">
      <p class="stat-name">${i.n}</p>
      <p class="stat-val">${i.v}</p>
      <p class="stat-unit">${i.u}</p>
    </div>`).join('');
}

/* ═══════════════════════════════════════════════════
   ANOMALY TABLE
   ═══════════════════════════════════════════════════ */
function updateAnomalyTable(anomalies) {
  const tbody = $('anomaly-tbody');
  if (!anomalies.length) {
    tbody.innerHTML = '<tr><td colspan="6" class="table-empty">No anomalies detected. Try adjusting sensitivity.</td></tr>';
    return;
  }
  tbody.innerHTML = anomalies.map(a => `
    <tr class="animate-in">
      <td>${fmtDate(a.ts)}</td>
      <td>${(a.value || 0).toFixed(2)} kW</td>
      <td>${(a.zScore || 0).toFixed(3)}</td>
      <td><span class="severity severity--${a.severity}">${a.severity}</span></td>
      <td><span class="anom-type anom-type--${a.type}">${a.type}</span></td>
      <td class="cause-cell">${a.cause || '—'}</td>
    </tr>`).join('');
}

/* ═══════════════════════════════════════════════════
   LIVE FEED
   ═══════════════════════════════════════════════════ */
function startLiveFeed() {
  if (state.isLive) return;
  state.isLive = true;
  state.liveCount = 0;

  $('live-badge').classList.add('is-live');
  $('live-label').textContent = 'LIVE';
  $('btn-live-toggle').innerHTML = `
    <svg viewBox="0 0 20 20" fill="currentColor" style="width:16px;height:16px">
      <path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM7 8a1 1 0 012 0v4a1 1 0 11-2 0V8zm5-1a1 1 0 00-1 1v4a1 1 0 102 0V8a1 1 0 00-1-1z" clip-rule="evenodd"/>
    </svg> Stop Live Feed`;
  $('btn-live-toggle').classList.replace('btn-primary', 'btn-danger');

  showToast('Live feed started', 'info');

  state.liveTimer = setInterval(async () => {
    const now = new Date();
    const prev = state.rawData.length ? state.rawData[state.rawData.length - 1].value : 50;
    const hour = now.getHours();
    const base = 40 + 30 * Math.sin((hour - 6) * Math.PI / 12);
    const noise = (Math.random() - 0.5) * 10;
    const spike = Math.random() < 0.05 ? (Math.random() * 60 + 30) * (Math.random() < 0.5 ? 1 : -1) : 0;
    const value = +Math.max(2, prev * 0.7 + base * 0.3 + noise + spike).toFixed(2);

    state.rawData.push({ ts: now, value, isInjected: spike !== 0 });
    if (state.rawData.length > 300) state.rawData.shift();
    state.liveCount++;
    await runDetection();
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
    </svg> Start Live Feed`;
  $('btn-live-toggle').classList.replace('btn-danger', 'btn-primary');
  showToast(`Live feed stopped after ${state.liveCount} readings`, 'info');
}

/* ═══════════════════════════════════════════════════
   CSV EXPORT
   ═══════════════════════════════════════════════════ */
function exportCSV() {
  if (!state.anomalies.length) { showToast('No anomalies to export', 'error'); return; }
  const hdr = 'Timestamp,Value (kW),ML Score,Severity,Type,Probable Cause\n';
  const rows = state.anomalies.map(a =>
    `"${fmtDate(a.ts)}",${a.value},${(a.zScore || 0).toFixed(4)},${a.severity},${a.type},"${a.cause || ''}"`
  ).join('\n');
  const blob = new Blob([hdr + rows], { type: 'text/csv' });
  const url = URL.createObjectURL(blob);
  const link = Object.assign(document.createElement('a'), { href: url, download: `energy-anomaly-${new Date().toISOString().slice(0,10)}.csv` });
  link.click();
  URL.revokeObjectURL(url);
  showToast(`Exported ${state.anomalies.length} anomalies`, 'success');
}

/* ═══════════════════════════════════════════════════
   TOAST
   ═══════════════════════════════════════════════════ */
const ICONS = {
  success: '<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M10 18a8 8 0 100-16 8 8 0 000 16zm3.707-9.293a1 1 0 00-1.414-1.414L9 10.586 7.707 9.293a1 1 0 00-1.414 1.414l2 2a1 1 0 001.414 0l4-4z" clip-rule="evenodd"/></svg>',
  error:   '<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zM8.707 7.293a1 1 0 00-1.414 1.414L8.586 10l-1.293 1.293a1 1 0 101.414 1.414L10 11.414l1.293 1.293a1 1 0 001.414-1.414L11.414 10l1.293-1.293a1 1 0 00-1.414-1.414L10 8.586 8.707 7.293z" clip-rule="evenodd"/></svg>',
  info:    '<svg class="toast-icon" viewBox="0 0 20 20" fill="currentColor"><path fill-rule="evenodd" d="M18 10a8 8 0 11-16 0 8 8 0 0116 0zm-7-4a1 1 0 11-2 0 1 1 0 012 0zM9 9a1 1 0 000 2v3a1 1 0 001 1h1a1 1 0 100-2v-3a1 1 0 00-1-1H9z" clip-rule="evenodd"/></svg>',
};

function showToast(msg, type = 'info') {
  const el = document.createElement('div');
  el.className = `toast toast--${type}`;
  el.innerHTML = `${ICONS[type] || ICONS.info}<span>${msg}</span>`;
  $('toast-container').appendChild(el);
  setTimeout(() => {
    el.classList.add('toast-fade-out');
    setTimeout(() => el.remove(), 400);
  }, 3500);
}

/* ═══════════════════════════════════════════════════
   EVENT LISTENERS
   ═══════════════════════════════════════════════════ */
document.addEventListener('DOMContentLoaded', () => {

  // ── Upload zone ──
  const zone = $('upload-zone');
  const input = $('file-input');

  zone.addEventListener('dragover', e => { e.preventDefault(); zone.classList.add('drag-over'); });
  zone.addEventListener('dragleave', () => zone.classList.remove('drag-over'));
  zone.addEventListener('drop', e => {
    e.preventDefault();
    zone.classList.remove('drag-over');
    if (e.dataTransfer.files.length) handleFileUpload(e.dataTransfer.files[0]);
  });
  input.addEventListener('change', () => { if (input.files.length) handleFileUpload(input.files[0]); });
  $('btn-browse').addEventListener('click', e => { e.preventDefault(); e.stopPropagation(); input.click(); });

  // ── Demo profiles ──
  $('demo-residential').addEventListener('click', () => loadData('residential'));
  $('demo-industrial').addEventListener('click', () => loadData('industrial'));
  $('demo-office').addEventListener('click', () => loadData('office'));

  // ── Dashboard controls ──
  $('btn-clear-data').addEventListener('click', () => {
    if (state.isLive) stopLiveFeed();
    $('dashboard').style.display = 'none';
    $('upload-section').style.display = '';
  });

  $('btn-live-toggle').addEventListener('click', () => state.isLive ? stopLiveFeed() : startLiveFeed());
  $('btn-run-ml').addEventListener('click', () => runDetection());
  $('btn-export').addEventListener('click', exportCSV);

  $('select-method').addEventListener('change', e => {
    state.method = e.target.value;
    runDetection();
    showToast(`Algorithm: ${e.target.options[e.target.selectedIndex].text}`, 'info');
  });

  $('slider-sensitivity').addEventListener('input', e => {
    state.sensitivity = parseFloat(e.target.value);
    $('sensitivity-val').textContent = `${Math.round(state.sensitivity * 100)}%`;
  });
  $('slider-sensitivity').addEventListener('change', () => runDetection());

  $('slider-window').addEventListener('input', e => {
    $('window-val').textContent = `${e.target.value} pts`;
  });
  $('slider-window').addEventListener('change', e => {
    state.windowHours = parseInt(e.target.value);
    if (state.isLive) stopLiveFeed();
    if (state.profile && state.profile !== 'uploaded') loadData(state.profile);
  });

  // ── Initial state ──
  $('upload-section').style.display = '';
  $('dashboard').style.display = 'none';
  $('sensitivity-val').textContent = `${Math.round(state.sensitivity * 100)}%`;
  $('window-val').textContent = `${state.windowHours} pts`;
});
