"""Render the local Equation playground page."""

import html
import json
import shlex
from typing import TypedDict


class Example(TypedDict):
    label: str
    equation: str
    initial: dict[str, float]


EXAMPLES: list[Example] = [
    {
        "label": "Cosine",
        "equation": "b + a*cos(theta)",
        "initial": {"b": 0.3, "a": 1.0},
    },
    {
        "label": "Double Gaussian",
        "equation": "b + a1*exp(-0.5*(wrap(theta-m)/s)**2) + a2*exp(-0.5*(wrap(theta-m-pi)/s)**2)",
        "initial": {"m": 0.73, "b": 0.24, "a1": 2.1, "a2": 0.4, "s": 0.38},
    },
    {
        "label": "Two harmonics",
        "equation": "b + a1*cos(theta) + c1*sin(theta) + a2*cos(2*theta) + c2*sin(2*theta)",
        "initial": {"b": 0.3, "a1": 1.0, "c1": 0.2, "a2": 0.3, "c2": 0.0},
    },
    {
        "label": "Von Mises bump",
        "equation": "b + a*exp(c*cos(theta-m))",
        "initial": {"b": 0.2, "a": 0.4, "c": 1.2, "m": 0.8},
    },
]

STYLE = r"""
*{box-sizing:border-box}
body{margin:0;background:var(--bg);color:var(--fg);font:14px/1.5 system-ui,-apple-system,"Segoe UI",sans-serif;color-scheme:dark;
--bg:#101721;--fg:#edf4fc;--muted:#acbfd0;--panel:#182331;--line:#41546a;--accent:#b7ecff;--active:#80e8cd;
--grid:#263647;--node:#222f40;--node-line:#899aae;--node-sub:#bfd0e1;--route:#657686;--route-node:#263647;
--code:#c3e9de;--shell-line:#344759;--accent-2:#59d8c6;--danger:#ff9a93;--focus:#80e8cd;--input:#0b111b}
body.light{color-scheme:light;--bg:#f5f7fa;--fg:#1b2530;--muted:#5b6b7c;--panel:#ffffff;--line:#c3ccd7;
--accent:#1c6a9c;--active:#0f7a68;--grid:#e1e6ec;--node:#ffffff;--node-line:#8da0b3;--node-sub:#48596a;
--route:#8da0b3;--route-node:#e7edf3;--code:#0f5c4d;--shell-line:#c3ccd7;--accent-2:#0f7a68;
--danger:#b42318;--focus:#0f7a68;--input:#ffffff}
@media (prefers-color-scheme: light){
body:not(.dark){color-scheme:light;--bg:#f5f7fa;--fg:#1b2530;--muted:#5b6b7c;--panel:#ffffff;--line:#c3ccd7;
--accent:#1c6a9c;--active:#0f7a68;--grid:#e1e6ec;--node:#ffffff;--node-line:#8da0b3;--node-sub:#48596a;
--route:#8da0b3;--route-node:#e7edf3;--code:#0f5c4d;--shell-line:#c3ccd7;--accent-2:#0f7a68;
--danger:#b42318;--focus:#0f7a68;--input:#ffffff}}
main{max-width:1180px;margin:auto;padding:20px}
h1{font-size:28px;line-height:1.15;margin:0 0 6px}
h2{font-size:19px;margin:0 0 10px}
h3{font-size:16px;margin:0 0 8px}
p{margin:8px 0}
a{color:var(--accent)}
a:focus-visible,button:focus-visible,input:focus-visible,select:focus-visible,textarea:focus-visible,
summary:focus-visible,.table-wrap:focus-visible{outline:3px solid var(--focus);outline-offset:2px}
.skip{position:absolute;left:-9999px;top:0;background:var(--panel);color:var(--accent);padding:8px 12px;z-index:10}
.skip:focus{left:8px;top:8px}
.eyebrow{color:var(--accent-2);font-weight:700;letter-spacing:.08em;text-transform:uppercase;font-size:12px;margin:0}
.lede{color:var(--muted);max-width:760px;margin:0;font-size:16px}
.tabs{display:flex;align-items:center;flex-wrap:wrap;gap:8px 16px;margin:16px 0;padding:10px 0;border-block:1px solid var(--shell-line)}
.tabs a{color:var(--accent);text-decoration:none;padding:4px 2px}
.tabs a:hover{text-decoration:underline}
.tabs a.active{color:var(--active);font-weight:700}
.tabs button{margin-left:auto}
.notice{border:1px solid var(--line);border-left:5px solid var(--accent-2);background:var(--panel);border-radius:8px;padding:12px 14px;color:var(--fg)}
.notice strong{color:var(--accent)}
.layout{display:grid;grid-template-columns:minmax(320px,5fr) minmax(0,7fr);gap:16px;align-items:start}
.card{background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:18px;min-width:0}
.field{margin:14px 0}
label{display:block;font-weight:650;margin-bottom:6px}
input,select,textarea{width:100%;background:var(--input);color:var(--fg);border:1px solid var(--line);border-radius:8px;padding:10px 11px;font:inherit}
input,textarea{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:13px}
textarea{min-height:118px;resize:vertical}
.help{color:var(--muted);font-size:13px}
.help code,.inline-code{color:var(--code);font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace}
.actions{display:flex;flex-wrap:wrap;gap:10px;margin:18px 0 8px}
button{font:inherit;color:var(--accent);background:var(--panel);border:1px solid var(--line);border-radius:8px;cursor:pointer;padding:8px 13px}
button:hover{border-color:var(--active)}
button:disabled{opacity:.45;cursor:default}
button.primary{background:var(--active);border-color:var(--active);color:var(--bg);font-weight:750}
button.secondary{background:var(--route-node)}
progress{width:100%;height:18px;accent-color:var(--accent-2);margin:8px 0}
.status{color:var(--accent-2);min-height:1.5em}
.error{color:var(--danger);border:1px solid var(--danger);border-radius:8px;padding:10px 12px;overflow-wrap:anywhere}
.saved-result{border-top:1px solid var(--line);margin-top:18px;padding-top:14px}
.metrics{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:10px;margin:12px 0}
.metrics div{border:1px solid var(--shell-line);border-radius:8px;padding:9px 10px;min-width:0}
.metrics dt{color:var(--muted);font-size:12px;text-transform:uppercase;letter-spacing:.04em}
.metrics dd{margin:3px 0 0;font-variant-numeric:tabular-nums;overflow-wrap:anywhere}
#chart{display:block;width:100%;height:auto;background:var(--input);border:1px solid var(--shell-line);border-radius:10px}
#chart text{fill:var(--muted);font-size:12px}
#chart .grid-line{stroke:var(--grid);stroke-width:1}
#chart .axis-line{stroke:var(--muted);stroke-width:1.5}
#chart .curve{stroke:var(--accent-2);stroke-width:2.5;fill:none}
#chart .chart-empty{fill:var(--muted);font-size:14px}
.chart-summary{overflow-wrap:anywhere;color:var(--fg)}
.metrics-line{color:var(--accent);font-weight:650;font-variant-numeric:tabular-nums}
.values{margin-top:10px}
.values ol{max-height:240px;overflow:auto;margin:8px 0;padding-left:2em;color:var(--muted)}
.values li{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;padding:2px 0}
.history{margin-top:16px}
.history-head{display:flex;justify-content:space-between;align-items:start;gap:14px;flex-wrap:wrap}
.history-actions{display:flex;gap:8px;flex-wrap:wrap}
.table-wrap{overflow:auto;border:1px solid var(--line);border-radius:10px;margin-top:12px}
table{border-collapse:collapse;width:100%;min-width:980px}
caption{text-align:left;font-weight:700;padding:10px 12px;background:var(--node)}
th,td{border-top:1px solid var(--shell-line);padding:9px 10px;text-align:left;vertical-align:top;overflow-wrap:anywhere}
thead th{background:var(--node);color:var(--node-sub);border-top:0;font-size:12px;text-transform:uppercase;letter-spacing:.03em}
td{font-variant-numeric:tabular-nums}
td.equation-cell,td.initial-cell{font-family:ui-monospace,SFMono-Regular,Menlo,Consolas,monospace;font-size:12px;color:var(--code)}
td.actions-cell button{display:block;margin:0 0 6px;white-space:nowrap}
footer{color:var(--muted);font-size:13px;margin-top:16px}
@media (max-width:900px){
.layout{grid-template-columns:1fr}
main{padding:14px}
h1{font-size:24px}
.tabs button{margin-left:0}
.metrics{grid-template-columns:1fr}
}
@media (prefers-reduced-motion: reduce){
*{scroll-behavior:auto !important}
}
"""

SCRIPT = r"""
const $ = selector => document.querySelector(selector);
const form = $('#playground-form');
const exampleSelect = $('#example');
const equationInput = $('#equation');
const initialInput = $('#initial');
const previewButton = $('#preview');
const fitButton = $('#fit-save');
const progress = $('#progress');
const statusEl = $('#status');
const errorEl = $('#error');
const svg = $('#chart');
const chartRoot = $('#chart-root');
const chartTitle = $('#chart-title');
const chartDesc = $('#chart-desc');
const chartSummary = $('#chart-summary');
const chartValues = $('#chart-values');
const previewMetrics = $('#preview-metrics');
const savedResult = $('#saved-result');
const savedNote = $('#saved-note');
const historyStatus = $('#history-status');
const trialsBody = $('#trials-body');
const refreshButton = $('#refresh-trials');
const exportAllButton = $('#export-all');
const exportSavedButton = $('#export-saved');
const FIT_LABEL = 'Fit & save';
let busy = false;
let trials = [];
let lastSaved = null;
let examples = [];
try { examples = JSON.parse($('#examples').textContent || '[]'); } catch { examples = []; }
const themeToggle = $('#theme-toggle');

function effectiveTheme() {
  if (document.body.classList.contains('light')) return 'light';
  if (document.body.classList.contains('dark')) return 'dark';
  return window.matchMedia('(prefers-color-scheme: light)').matches ? 'light' : 'dark';
}
function paintThemeToggle() {
  const next = effectiveTheme() === 'light' ? 'dark' : 'light';
  themeToggle.dataset.themeToggle = next;
  themeToggle.textContent = next === 'light' ? 'Dark mode' : 'Light mode';
  themeToggle.setAttribute('aria-label', next === 'light' ? 'Switch to dark mode' : 'Switch to light mode');
}
try {
  const savedTheme = localStorage.getItem('frontier-theme');
  if (savedTheme === 'light' || savedTheme === 'dark') {
    document.body.classList.remove('light', 'dark');
    document.body.classList.add(savedTheme);
  }
} catch {}
paintThemeToggle();
themeToggle.addEventListener('click', () => {
  const next = effectiveTheme() === 'light' ? 'dark' : 'light';
  document.body.classList.toggle('light', next === 'light');
  document.body.classList.toggle('dark', next === 'dark');
  try { localStorage.setItem('frontier-theme', next); } catch {}
  paintThemeToggle();
});
if (window.matchMedia) {
  const scheme = window.matchMedia('(prefers-color-scheme: light)');
  if (scheme.addEventListener) scheme.addEventListener('change', paintThemeToggle);
}

function setStatus(message) { statusEl.textContent = message || ''; }
function showError(message) {
  errorEl.textContent = message;
  errorEl.hidden = false;
}
function clearError() {
  errorEl.textContent = '';
  errorEl.hidden = true;
}
function setBusy(value) {
  busy = value;
  previewButton.disabled = value;
  fitButton.disabled = value;
  refreshButton.disabled = value;
  exportAllButton.disabled = value;
  if (lastSaved) exportSavedButton.disabled = value;
  document.querySelector('main').setAttribute('aria-busy', String(value));
}
function formatNumber(value) {
  if (typeof value !== 'number' || !Number.isFinite(value)) return '—';
  return String(Number(value.toPrecision(6)));
}
function formatValue(value) {
  return typeof value === 'number' ? formatNumber(value) : String(value);
}
function formatParameters(value) {
  if (value === undefined || value === null || value === '') return '—';
  if (Array.isArray(value)) return value.length ? '{' + value.map(formatValue).join(', ') + '}' : '—';
  if (typeof value === 'object') {
    const parts = Object.entries(value).map(([name, item]) => name + ': ' + formatValue(item));
    return parts.length ? '{' + parts.join(', ') + '}' : '—';
  }
  return formatValue(value);
}
function formatExampleParameters(trial) {
  const value = trial.example_parameters;
  if (Array.isArray(value) && trial.initial && typeof trial.initial === 'object' && !Array.isArray(trial.initial)) {
    const names = Object.keys(trial.initial);
    if (names.length === value.length) {
      return '{' + names.map((name, i) => name + ': ' + formatValue(value[i])).join(', ') + '}';
    }
  }
  return formatParameters(value);
}
function formatProtocol(value) {
  if (value === undefined || value === null || value === '') return 'Not recorded';
  if (typeof value === 'string') return value;
  try { return JSON.stringify(value); } catch { return String(value); }
}
function formatInitial(value) {
  if (value === undefined || value === null) return '—';
  if (typeof value === 'object') return JSON.stringify(value);
  return String(value);
}
function parameterCount(trial) {
  if (typeof trial.parameters === 'number' && Number.isFinite(trial.parameters)) return formatNumber(trial.parameters);
  if (trial.initial && typeof trial.initial === 'object' && !Array.isArray(trial.initial)) {
    return String(Object.keys(trial.initial).length);
  }
  return '—';
}
function errorMessage(error, fallback) {
  return error && error.message ? error.message : fallback;
}
async function readJson(response) {
  let data = null;
  try { data = await response.json(); } catch { data = null; }
  if (data && typeof data.error === 'string' && data.error) throw new Error(data.error);
  if (!response.ok) throw new Error('Request failed (' + response.status + ')');
  return data;
}
async function postJson(path, payload) {
  const response = await fetch(path, {
    method: 'POST',
    headers: {'Content-Type': 'application/json', 'X-Playground': '1'},
    body: JSON.stringify(payload)
  });
  return readJson(response);
}
function editorPayload() {
  const equation = equationInput.value.trim();
  if (!equation) {
    showError('Enter an equation using theta and the parameters listed in the initial JSON.');
    equationInput.focus();
    return null;
  }
  let initial;
  try {
    initial = JSON.parse(initialInput.value);
  } catch (error) {
    showError('Initial parameters must be valid JSON: ' + errorMessage(error, 'could not parse the JSON.'));
    initialInput.focus();
    return null;
  }
  if (!initial || typeof initial !== 'object' || Array.isArray(initial)) {
    showError('Initial parameters must be a JSON object, for example {"b": 0.3, "a": 1.0}.');
    initialInput.focus();
    return null;
  }
  return {equation, initial};
}
function svgElement(tag, attributes, text) {
  const element = document.createElementNS(svg.namespaceURI, tag);
  for (const [name, value] of Object.entries(attributes || {})) element.setAttribute(name, String(value));
  if (text !== undefined) element.textContent = text;
  return element;
}
function ticks(low, high, count) {
  const values = [];
  for (let i = 0; i <= count; i++) values.push(low + (high - low) * i / count);
  return values;
}
function drawChart(angles, values) {
  chartRoot.replaceChildren();
  const pairs = angles.map((angle, i) => [angle, values[i]]).filter(([angle, value]) => Number.isFinite(angle) && Number.isFinite(value));
  const xs = pairs.length ? pairs.map(pair => pair[0]) : [0, 2 * Math.PI];
  const ys = pairs.length ? pairs.map(pair => pair[1]) : [-1, 1];
  let xLow = Math.min(...xs), xHigh = Math.max(...xs);
  if (xLow === xHigh) { xLow -= 1; xHigh += 1; }
  const rawYLow = Math.min(...ys), rawYHigh = Math.max(...ys);
  const yPad = (rawYHigh - rawYLow) * 0.08 || 1;
  const yLow = rawYLow - yPad, yHigh = rawYHigh + yPad;
  const left = 64, right = 688, top = 24, bottom = 312;
  const x = value => left + (value - xLow) / (xHigh - xLow) * (right - left);
  const y = value => bottom - (value - yLow) / (yHigh - yLow) * (bottom - top);
  for (const tick of ticks(yLow, yHigh, 5)) {
    chartRoot.append(svgElement('line', {x1: left, x2: right, y1: y(tick), y2: y(tick), class: 'grid-line'}));
    chartRoot.append(svgElement('text', {x: left - 8, y: y(tick) + 4, 'text-anchor': 'end'}, formatNumber(tick)));
  }
  for (const tick of ticks(xLow, xHigh, 6)) {
    chartRoot.append(svgElement('line', {x1: x(tick), x2: x(tick), y1: top, y2: bottom, class: 'grid-line'}));
    chartRoot.append(svgElement('text', {x: x(tick), y: bottom + 22, 'text-anchor': 'middle'}, formatNumber(tick)));
  }
  chartRoot.append(svgElement('line', {x1: left, x2: right, y1: bottom, y2: bottom, class: 'axis-line'}));
  chartRoot.append(svgElement('line', {x1: left, x2: left, y1: top, y2: bottom, class: 'axis-line'}));
  chartRoot.append(svgElement('text', {x: (left + right) / 2, y: 348, 'text-anchor': 'middle'}, 'Angle θ (radians)'));
  chartRoot.append(svgElement('text', {x: 18, y: (top + bottom) / 2, 'text-anchor': 'middle', transform: 'rotate(-90 18 ' + ((top + bottom) / 2) + ')'}, 'Response'));
  if (pairs.length > 1) {
    const path = pairs.map(([angle, value], i) => (i ? 'L' : 'M') + x(angle).toFixed(2) + ',' + y(value).toFixed(2)).join('');
    chartRoot.append(svgElement('path', {d: path, class: 'curve'}));
  } else if (!pairs.length) {
    chartRoot.append(svgElement('text', {x: (left + right) / 2, y: (top + bottom) / 2, 'text-anchor': 'middle', class: 'chart-empty'}, 'No preview drawn yet'));
  }
  let summary;
  if (pairs.length) {
    const lowPair = pairs.reduce((best, pair) => pair[1] < best[1] ? pair : best, pairs[0]);
    const highPair = pairs.reduce((best, pair) => pair[1] > best[1] ? pair : best, pairs[0]);
    summary = 'Initial-parameter preview: response ranges from ' + formatNumber(lowPair[1]) + ' to ' +
      formatNumber(highPair[1]) + ' for angles ' + formatNumber(Math.min(...xs)) + ' to ' + formatNumber(Math.max(...xs)) +
      ' radians (' + formatNumber(Math.min(...xs) * 180 / Math.PI) + '° to ' + formatNumber(Math.max(...xs) * 180 / Math.PI) +
      '°). Minimum ' + formatNumber(lowPair[1]) + ' at ' + formatNumber(lowPair[0]) + ' radians; maximum ' +
      formatNumber(highPair[1]) + ' at ' + formatNumber(highPair[0]) + ' radians.';
  } else {
    summary = 'No preview drawn yet. Press Preview initial to draw the equation at its initial parameters.';
  }
  chartTitle.textContent = 'Initial-parameter preview curve';
  chartDesc.textContent = summary;
  chartSummary.textContent = summary;
  svg.setAttribute('aria-label', summary);
  chartValues.replaceChildren();
  if (pairs.length) {
    for (const [angle, value] of pairs) {
      const item = document.createElement('li');
      item.textContent = 'θ ' + formatNumber(angle) + ' rad (' + formatNumber(angle * 180 / Math.PI) + '°) → ' + formatNumber(value);
      chartValues.append(item);
    }
  } else {
    const item = document.createElement('li');
    item.textContent = 'No values yet.';
    chartValues.append(item);
  }
}
function startProgress(label) {
  progress.hidden = false;
  progress.removeAttribute('value');
  progress.setAttribute('aria-label', label);
}
function stopProgress() {
  progress.hidden = true;
}

async function runPreview() {
  if (busy) return;
  const payload = editorPayload();
  if (!payload) return;
  const {equation, initial} = payload;
  clearError();
  setBusy(true);
  startProgress('Preview progress');
  setStatus('Previewing initial parameters — no data is used and no fitting runs…');
  try {
    const data = await postJson('/api/playground/preview', {equation, initial});
    if (!data || !Array.isArray(data.angles) || !Array.isArray(data.values) ||
        !data.angles.length || data.angles.length !== data.values.length) {
      throw new Error('Preview response must contain matching angles and values arrays.');
    }
    drawChart(data.angles, data.values);
    previewMetrics.textContent = 'Complexity ' + formatNumber(data.complexity) + ' · Parameters ' + formatNumber(data.parameters);
    setStatus('Preview drawn from the initial parameters. No data was used.');
  } catch (error) {
    showError(errorMessage(error, 'Preview failed.'));
  } finally {
    stopProgress();
    setBusy(false);
  }
}

function showSavedFit(saved) {
  lastSaved = saved;
  updateCommands();
  savedResult.hidden = false;
  savedNote.textContent = 'This panel reports the fitted and saved result for trial ' +
    (saved.trial === undefined || saved.trial === null ? '—' : saved.trial) +
    '. The preview curve still shows the initial parameters, not the fitted curve.';
  $('#saved-trial').textContent = saved.trial === undefined || saved.trial === null ? '—' : String(saved.trial);
  $('#saved-refit-mse').textContent = formatNumber(saved.refit_mse);
  $('#saved-training-mse').textContent = formatNumber(saved.training_mse);
  $('#saved-complexity').textContent = formatNumber(saved.complexity);
  $('#saved-parameters').textContent = parameterCount(saved);
  $('#saved-example-parameters').textContent = formatExampleParameters(saved);
  $('#saved-protocol').textContent = formatProtocol(saved.protocol);
}
function downloadJson(filename, data) {
  const blob = new Blob([JSON.stringify(data, null, 2) + '\n'], {type: 'application/json'});
  const url = URL.createObjectURL(blob);
  const link = document.createElement('a');
  link.href = url;
  link.download = filename;
  document.body.append(link);
  link.click();
  link.remove();
  setTimeout(() => URL.revokeObjectURL(url), 0);
}
function trialFilename(trial) {
  const name = String(trial && trial.trial !== undefined && trial.trial !== null ? trial.trial : 'trial')
    .replace(/[^a-zA-Z0-9_-]+/g, '-').replace(/^-+|-+$/g, '') || 'trial';
  return 'playground-trial-' + name + '.json';
}
function updateCommands() {
  const output = $('#commands');
  const prefix = output.dataset.command;
  const quote = value => "'" + value.replaceAll("'", "'\\''") + "'";
  const proposal = ' --equation=' + quote(equationInput.value.trim()) + ' --initial=' + quote(initialInput.value.trim());
  const actions = ['preview' + proposal, 'fit' + proposal, 'history', 'charts'];
  if (lastSaved) {
    actions.push('history --trial ' + lastSaved.trial, 'curve --probe ' + lastSaved.trial + '-1');
  }
  output.textContent = actions.map(action => prefix + ' ' + action).join('\n\n');
}
function loadTrial(trial) {
  equationInput.value = typeof trial.equation === 'string' ? trial.equation : '';
  initialInput.value = JSON.stringify(trial.initial && typeof trial.initial === 'object' ? trial.initial : {}, null, 2);
  exampleSelect.value = '';
  updateCommands();
  clearError();
  setStatus('Loaded trial ' + (trial.trial === undefined || trial.trial === null ? '—' : trial.trial) +
    ' into the editor. Editing it here does not change the saved trial.');
  equationInput.scrollIntoView({block: 'start'});
  equationInput.focus({preventScroll: true});
  equationInput.select();
}
async function runFit() {
  if (busy) return;
  const payload = editorPayload();
  if (!payload) return;
  const {equation, initial} = payload;
  clearError();
  setBusy(true);
  fitButton.textContent = 'Fitting…';
  startProgress('Fit progress');
  setStatus('Fitting and saving… This may take a moment, and duplicate submits are blocked while it runs.');
  try {
    const saved = await postJson('/api/playground/trials', {equation, initial});
    if (!saved || typeof saved !== 'object' || Array.isArray(saved)) {
      throw new Error('Fit response must be a saved trial object.');
    }
    showSavedFit(saved);
    const existing = saved.trial === undefined || saved.trial === null ? -1 :
      trials.findIndex(trial => trial.trial === saved.trial);
    if (existing >= 0) trials[existing] = saved;
    else trials.push(saved);
    renderTrials();
    setStatus('Saved trial ' + (saved.trial === undefined || saved.trial === null ? '—' : saved.trial) +
      '. The preview curve still shows initial parameters, not the fitted curve.');
  } catch (error) {
    showError(errorMessage(error, 'Fit & save failed.'));
  } finally {
    fitButton.textContent = FIT_LABEL;
    stopProgress();
    setBusy(false);
  }
}
function textCell(text, className) {
  const cell = document.createElement('td');
  if (className) cell.className = className;
  cell.textContent = text;
  return cell;
}
function actionButton(label, ariaLabel, handler) {
  const button = document.createElement('button');
  button.type = 'button';
  button.textContent = label;
  button.setAttribute('aria-label', ariaLabel);
  button.addEventListener('click', handler);
  return button;
}
function renderTrials() {
  trialsBody.replaceChildren();
  if (!trials.length) {
    const row = document.createElement('tr');
    const cell = textCell('No saved trials yet.');
    cell.colSpan = 10;
    row.append(cell);
    trialsBody.append(row);
    return;
  }
  trials.forEach((trial, index) => {
    const label = trial.trial === undefined || trial.trial === null ? index + 1 : trial.trial;
    const row = document.createElement('tr');
    row.append(textCell(String(label)));
    row.append(textCell(typeof trial.equation === 'string' && trial.equation ? trial.equation : '—', 'equation-cell'));
    row.append(textCell(formatInitial(trial.initial), 'initial-cell'));
    row.append(textCell(formatNumber(trial.refit_mse)));
    row.append(textCell(formatNumber(trial.training_mse)));
    row.append(textCell(formatNumber(trial.complexity)));
    row.append(textCell(parameterCount(trial)));
    row.append(textCell(formatExampleParameters(trial)));
    row.append(textCell(formatProtocol(trial.protocol)));
    const actions = document.createElement('td');
    actions.className = 'actions-cell';
    actions.append(actionButton('Reuse / edit', 'Load trial ' + label + ' into the editor', () => loadTrial(trial)));
    actions.append(actionButton('Export JSON', 'Export trial ' + label + ' as JSON', () => downloadJson(trialFilename(trial), trial)));
    row.append(actions);
    trialsBody.append(row);
  });
}
async function loadTrials() {
  historyStatus.textContent = 'Loading saved trials…';
  try {
    const response = await fetch('/api/playground/trials', {
      headers: {'Accept': 'application/json'},
      cache: 'no-store'
    });
    const data = await readJson(response);
    const list = Array.isArray(data) ? data : (data && Array.isArray(data.trials) ? data.trials : null);
    if (!list) throw new Error('Saved trials response must be a JSON list.');
    trials = list.filter(trial => trial && typeof trial === 'object' && !Array.isArray(trial));
    renderTrials();
    historyStatus.textContent = trials.length ?
      trials.length + ' saved trial' + (trials.length === 1 ? '' : 's') + '.' : 'No saved trials yet.';
  } catch (error) {
    trials = [];
    renderTrials();
    historyStatus.textContent = 'Saved trials unavailable: ' + errorMessage(error, 'request failed.');
  }
}

form.addEventListener('submit', event => {
  event.preventDefault();
  void runPreview();
});
fitButton.addEventListener('click', () => { void runFit(); });
refreshButton.addEventListener('click', () => {
  if (busy) return;
  void loadTrials();
});
exportAllButton.addEventListener('click', () => {
  if (!trials.length) {
    historyStatus.textContent = 'No saved trials to export.';
    return;
  }
  downloadJson('playground-trials.json', trials);
  historyStatus.textContent = 'Exported ' + trials.length + ' saved trial' + (trials.length === 1 ? '' : 's') + ' as JSON.';
});
exportSavedButton.addEventListener('click', () => {
  if (!lastSaved) return;
  downloadJson(trialFilename(lastSaved), lastSaved);
});
exampleSelect.addEventListener('change', () => {
  if (exampleSelect.value === '') return;
  const example = examples[Number(exampleSelect.value)];
  if (!example) return;
  equationInput.value = typeof example.equation === 'string' ? example.equation : '';
  initialInput.value = JSON.stringify(example.initial && typeof example.initial === 'object' ? example.initial : {}, null, 2);
  updateCommands();
  clearError();
  setStatus('Starter example loaded. Press Preview initial to draw it, or edit the equation and initial parameters first.');
});
for (const input of [equationInput, initialInput]) {
  input.addEventListener('input', () => { exampleSelect.value = ''; updateCommands(); });
}

updateCommands();
drawChart([], []);
loadTrials();
"""

PAGE = r"""<!doctype html><html lang="en"><head><meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<meta name="description" content="Explore equations with an initial-parameter preview and explicit fit-and-save trials.">
<title>Equation playground · Knowledge frontier</title>
<style>%%STYLE%%</style></head>
<body%%BODY_ATTR%%>
<a class="skip" href="#equation-heading">Skip to equation editor</a>
<main>
<header>
<p class="eyebrow">Knowledge frontier</p>
<h1>Equation playground</h1>
<p class="lede">Sketch a periodic equation, preview it at your initial parameters, then explicitly fit and save a trial against the exploration data.</p>
</header>
<nav class="tabs" aria-label="Views">
<a href="/">Frontier</a>
<a href="/charts">Charts</a>
<a class="active" href="/playground" aria-current="page">Playground</a>
<button id="theme-toggle" type="button" data-theme-toggle="%%TOGGLE%%" aria-label="Switch colour theme">%%TOGGLE_LABEL%%</button>
</nav>
<p class="notice"><strong>Exploration only.</strong> Preview uses no data and only draws your initial parameters. Nothing is fitted or saved until you press <strong>Fit &amp; save</strong>; a saved trial is an exploration record, not a promotion into the frontier results.</p>
<noscript><p class="error">JavaScript is needed to preview, fit, and load saved playground trials. The equation editor and starter examples below are still visible.</p></noscript>
<div class="layout">
<section class="card" aria-labelledby="equation-heading">
<h2 id="equation-heading">Equation editor</h2>
<p class="help">Solver: %%SOLVER%%</p>
<form id="playground-form" novalidate>
<div class="field">
<label for="example">Starter example</label>
<select id="example" aria-describedby="example-help">%%OPTIONS%%
<option value="">Custom / loaded trial</option>
</select>
<p class="help" id="example-help">Choose a starter, or edit the equation and initial parameters yourself.</p>
</div>
<div class="field">
<label for="equation">Equation</label>
<input id="equation" name="equation" type="text" value="%%EQUATION%%" autocomplete="off" autocapitalize="off" spellcheck="false" aria-describedby="grammar-help">
</div>
<div class="field">
<label for="initial">Initial parameters (JSON)</label>
<textarea id="initial" name="initial" rows="7" spellcheck="false" aria-describedby="initial-help grammar-help">%%INITIAL%%</textarea>
<p class="help" id="initial-help">A JSON object of parameter values, for example <code>{"b": 0.3, "a": 1.0}</code>.</p>
</div>
<p class="help" id="grammar-help">Grammar: <code>theta</code> is the angle in radians and <code>pi</code> is available. Use <code>+ - * / **</code>, <code>sin</code>, <code>cos</code>, <code>exp</code>, <code>tanh</code>, <code>abs</code>, <code>sqrt</code>, <code>wrap</code>, and optionally one comparison such as <code>theta &lt; c</code>. Every listed parameter must be used, <code>theta</code> must appear, and the result must repeat after 2π.</p>
<div class="actions">
<button id="preview" class="secondary" type="submit" aria-describedby="preview-note">Preview initial</button>
<button id="fit-save" class="primary" type="button">Fit &amp; save</button>
</div>
<p class="help" id="preview-note">Preview draws the curve from the initial parameters only. <strong>Fit &amp; save</strong> is the explicit step that fits the exploration data and saves a trial.</p>
<progress id="progress" max="100" hidden aria-label="Fit progress"></progress>
<p id="status" class="status" role="status" aria-live="polite"></p>
<p id="error" class="error" role="alert" hidden></p>
</form>
<details><summary>CLI equivalents</summary>
<p>Run from the server’s working directory. Each fit saves a new trial.</p>
<pre id="commands" style="white-space:pre-wrap;overflow-wrap:anywhere" data-command="%%COMMAND%%"></pre>
</details>
<section id="saved-result" class="saved-result" aria-labelledby="saved-heading" hidden>
<h3 id="saved-heading">Saved fit</h3>
<p id="saved-note" class="help"></p>
<dl class="metrics">
<div><dt>Trial</dt><dd id="saved-trial">—</dd></div>
<div><dt>Refit MSE</dt><dd id="saved-refit-mse">—</dd></div>
<div><dt>Training MSE</dt><dd id="saved-training-mse">—</dd></div>
<div><dt>Complexity</dt><dd id="saved-complexity">—</dd></div>
<div><dt>Parameters</dt><dd id="saved-parameters">—</dd></div>
<div><dt>Example parameters</dt><dd id="saved-example-parameters">—</dd></div>
<div><dt>Protocol</dt><dd id="saved-protocol">Not recorded</dd></div>
</dl>
<p class="help">Example parameters are recorded only when the fit provides them; older saved trials may show “—” instead. Protocol is shown as “Not recorded” for older trials without one.</p>
<button id="export-saved" type="button">Export JSON</button>
</section>
</section>
<section class="card" aria-labelledby="preview-heading">
<h2 id="preview-heading">Preview — initial parameters</h2>
<p class="help">This initial-parameter preview uses no data and runs no fitting. It draws exactly the values entered above, so it is <strong>not the fitted curve</strong>.</p>
<svg id="chart" viewBox="0 0 720 360" role="img" aria-labelledby="chart-title chart-desc" aria-describedby="chart-summary">
<title id="chart-title">Initial-parameter preview curve</title>
<desc id="chart-desc">No preview drawn yet. Press Preview initial to draw the equation at its initial parameters.</desc>
<g id="chart-root"></g>
</svg>
<p id="chart-summary" class="chart-summary">No preview yet. Press Preview initial to draw the equation at its initial parameters.</p>
<p id="preview-metrics" class="metrics-line">Complexity — · Parameters —</p>
<details class="values"><summary>Preview values as text</summary><ol id="chart-values"><li>No values yet.</li></ol></details>
<p class="help">Angles are in radians; the text summary and values list give the same preview without relying on the chart.</p>
</section>
</div>
<section class="card history" aria-labelledby="history-heading">
<div class="history-head">
<div>
<h2 id="history-heading">Saved trials</h2>
<p class="help">Saved playground trials from Fit &amp; save. Reuse / edit loads a trial into the editor without changing the saved record.</p>
</div>
<div class="history-actions">
<button id="refresh-trials" type="button">Refresh saved trials</button>
<button id="export-all" type="button">Export all JSON</button>
</div>
</div>
<p id="history-status" class="status" role="status" aria-live="polite">Loading saved trials…</p>
<div class="table-wrap" tabindex="0" aria-label="Saved trials table">
<table id="trials-table">
<caption>Saved playground trials</caption>
<thead><tr>
<th scope="col">Trial</th>
<th scope="col">Equation</th>
<th scope="col">Initial parameters</th>
<th scope="col">Refit MSE</th>
<th scope="col">Training MSE</th>
<th scope="col">Complexity</th>
<th scope="col">Parameters</th>
<th scope="col">Example parameters</th>
<th scope="col">Protocol</th>
<th scope="col">Actions</th>
</tr></thead>
<tbody id="trials-body"><tr><td colspan="10">Loading saved trials…</td></tr></tbody>
</table>
</div>
</section>
<footer><p>This local page has no external dependencies. Saved trials are exploration records for comparison and reuse; use the normal frontier process before treating an equation as a result.</p></footer>
</main>
<script type="application/json" id="examples">%%EXAMPLES_JSON%%</script>
<script>%%SCRIPT%%</script>
</body></html>
"""


def render(theme: str | None = None, *, options: list[str] | None = None, solver="jax") -> str:
    """Return the complete standalone Equation playground page."""
    mode = theme if theme in {"light", "dark"} else None
    first = EXAMPLES[0]
    command = shlex.join(["uv", "run", "edgar", "frontier-playground", *(options or [])])
    choices = "".join(
        f'<option value="{index}"{" selected" if index == 0 else ""}>{html.escape(example["label"])}</option>'
        for index, example in enumerate(EXAMPLES)
    )
    page = PAGE
    page = page.replace("%%SOLVER%%", "Rust · experimental, JAX scoring" if solver == "rust" else "JAX")
    page = page.replace("%%STYLE%%", STYLE)
    page = page.replace("%%SCRIPT%%", SCRIPT)
    page = page.replace("%%BODY_ATTR%%", f' class="{mode}"' if mode else "")
    page = page.replace("%%TOGGLE%%", "dark" if mode == "light" else "light")
    page = page.replace("%%TOGGLE_LABEL%%", "Dark mode" if mode == "light" else "Light mode")
    page = page.replace("%%OPTIONS%%", choices)
    page = page.replace("%%COMMAND%%", html.escape(command))
    page = page.replace("%%EQUATION%%", html.escape(first["equation"], quote=True))
    page = page.replace("%%INITIAL%%", html.escape(json.dumps(first["initial"], indent=2), quote=False))
    page = page.replace(
        "%%EXAMPLES_JSON%%",
        json.dumps(EXAMPLES, separators=(",", ":")).replace("<", "\\u003c"),
    )
    return page
