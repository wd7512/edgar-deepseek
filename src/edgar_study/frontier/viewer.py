"""Serve a local, read-only replay of a frontier wave."""

import json
import os
from collections import Counter, defaultdict
from contextlib import suppress
from hashlib import sha256
from html import escape
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from textwrap import wrap
from urllib.parse import parse_qs, urlsplit

from edgar_study.frontier.complexity import complexity, pareto_front
from edgar_study.frontier.seed import BASELINE_ID, baseline_node

MODES = {
    "single_idea": "Single-idea frontier",
    "combination": "AND combination",
    "revisit": "Revisit",
    "anomaly_detour": "Anomaly detour",
    "independent_root": "Independent root",
}

LAYOUT = {
    "width": (145, 145),
    "drift": (390, 80),
    "width-drift": (165, 240),
    "tip": (590, 145),
    "offset": (845, 90),
    "peak-pair": (750, 260),
    "harmonic": (190, 350),
    "window": (560, 405),
    "blend": (870, 385),
    BASELINE_ID: (500, 305),
}

STYLE = """
:root{color-scheme:dark;--bg:#101721;--fg:#edf4fc;--muted:#acbfd0;--panel:#182331;--line:#41546a;
--accent:#b7ecff;--active:#80e8cd;--grid:#263647;--node:#222f40;--node-line:#899aae;--node-sub:#bfd0e1;
--route:#657686;--route-node:#263647;--code:#c3e9de;--shell-line:#344759;--accent-2:#59d8c6}
body.light{color-scheme:light;--bg:#f5f7fa;--fg:#1b2530;--muted:#5b6b7c;--panel:#ffffff;--line:#c3ccd7;
--accent:#1c6a9c;--active:#0f7a68;--grid:#e1e6ec;--node:#ffffff;--node-line:#8da0b3;--node-sub:#48596a;
--route:#8da0b3;--route-node:#e7edf3;--code:#0f5c4d;--shell-line:#c3ccd7;--accent-2:#0f7a68}
*{box-sizing:border-box}body{margin:0;background:var(--bg);color:var(--fg);font:13px system-ui,sans-serif}
main{max-width:1250px;margin:auto;padding:12px 20px;position:relative}
h1{font-size:19px;margin:0}h2{font-size:15px;margin:0}p,small{color:var(--muted)}
.bar{display:flex;align-items:center;flex-wrap:wrap;gap:8px;margin:7px 0}
a,.pill{color:var(--accent);padding:2px 4px;text-decoration:none}a:hover{text-decoration:underline}
a.active{color:var(--active);font-weight:700}.graph-shell{position:relative;border-block:1px solid var(--shell-line)}
.graph{display:block;width:100%;height:min(var(--graph-h),max(125px,calc(100dvh - 155px)))}
.node{cursor:grab;touch-action:none;outline:none}.node:active{cursor:grabbing}
.node rect{fill:var(--node);stroke:var(--node-line);stroke-width:1.5}
.node.current rect,.node:focus-visible rect{stroke:var(--accent);stroke-width:2.5}
.node text{fill:var(--fg);font-size:12px;font-weight:650;text-anchor:middle;pointer-events:none;user-select:none}
.node .sub{fill:var(--node-sub);font-size:10px;font-weight:400}.route path{fill:none;stroke:var(--route);stroke-width:1.5}
.route circle{fill:var(--route-node);stroke:var(--route)}.route text{fill:var(--fg);font-size:9px;text-anchor:middle}
button{font:inherit;color:var(--accent);background:var(--panel);border:1px solid var(--line);border-radius:4px;cursor:pointer}
.inspector{position:absolute;right:0;top:0;width:min(360px,100%);max-height:100%;overflow:auto;z-index:1;
background:var(--panel);border:1px solid var(--line);border-radius:4px;padding:12px;overflow-wrap:anywhere}
.inspector>button{float:right;margin-left:8px}.probe{border-top:1px solid var(--line);margin-top:8px;padding-top:8px}
.tabs{display:flex;gap:14px;margin:6px 0 4px;align-items:center}.tabs a{font-weight:650}
.tabs [data-theme-toggle]{margin-left:auto}
.chart{margin:18px 0 6px}.chart h2{margin-bottom:6px}
summary{cursor:pointer;padding:3px 0}code{color:var(--code);white-space:pre-wrap}input{accent-color:var(--accent-2);max-width:150px}
"""

THEME_SCRIPT = """
const themeButton = document.querySelector('[data-theme-toggle]');
if (themeButton) themeButton.addEventListener('click', () => {
  const next = themeButton.dataset.themeToggle;
  try { localStorage.setItem('frontier-theme', next); } catch {}
  const url = new URL(location.href);
  if (next === 'dark') url.searchParams.delete('theme'); else url.searchParams.set('theme', next);
  location.href = url;
});
try {
  const saved = localStorage.getItem('frontier-theme');
  const url = new URL(location.href);
  if (saved === 'light' && !url.searchParams.has('theme')) {
    url.searchParams.set('theme', saved);
    location.replace(url);
  }
} catch {}
"""

SCRIPT = """
const $ = (q, el = document) => el.querySelector(q);
const $$ = (q, el = document) => Array.from(el.querySelectorAll(q));
const storageKey = 'frontier-layout:' + $('main').dataset.layout;
let positions = new Map(), dragging, selected;
try { positions = new Map(JSON.parse(localStorage.getItem(storageKey) || '[]')); } catch {}
function save() {
  try { localStorage.setItem(storageKey, JSON.stringify([...positions])); } catch {}
}
function setPosition(node, x, y) {
  node.setAttribute('transform', `translate(${x},${y})`);
  node.dataset.x = x;
  node.dataset.y = y;
}
function edge([x, y], [tx, ty], w, h, pad = 0) {
  const dx = tx - x, dy = ty - y;
  const scale = Math.min(1, 1 / Math.max(Math.abs(dx) / (w + pad), Math.abs(dy) / (h + pad)));
  return [x + dx * scale, y + dy * scale];
}
function drawArrows() {
  const nodes = new Map($$('.node').map(n => [n.dataset.node, [+n.dataset.x, +n.dataset.y]]));
  for (const route of $$('.route')) {
    const child = nodes.get(route.dataset.child);
    const paths = $$('path[data-parent]', route);
    const parents = paths.map(path => nodes.get(path.dataset.parent));
    if (parents.length === 1) {
      const [parent] = parents;
      paths[0].setAttribute('d', `M${edge(parent, child, 96, 34)} L${edge(child, parent, 96, 34, 3)}`);
      continue;
    }
    const center = parents.reduce(([x, y], [px, py]) => [x + px / parents.length, y + py / parents.length], [0, 0]);
    let dx = center[0] - child[0], dy = center[1] - child[1];
    if (!dx && !dy) dy = -1;
    const len = Math.hypot(dx, dy), offset = +route.dataset.offset;
    const anchor = [child[0] + dx / len * 160 - dy / len * offset, child[1] + dy / len * 125 + dx / len * offset];
    const joint = edge(child, anchor, 96, 34, 33);
    paths.forEach((path, i) => path.setAttribute('d',
      `M${edge(parents[i], joint, 96, 34)} L${edge(joint, parents[i], 12, 12)}`));
    $('.joint', route).setAttribute('transform', `translate(${joint})`);
    $('[data-out]', route).setAttribute('d', `M${edge(joint, child, 12, 12)} L${edge(child, joint, 96, 34, 3)}`);
  }
}
function applyLayout() {
  for (const node of $$('.node')) {
    setPosition(node, ...(positions.get(node.dataset.node) || [+node.dataset.homeX, +node.dataset.homeY]));
  }
  drawArrows();
}
function inspect(id, expanded = new Set()) {
  const detail = $$('.inspector').find(el => el.dataset.ideaDetail === id);
  for (const el of $$('.inspector')) el.hidden = el !== detail;
  selected = detail?.dataset.ideaDetail;
  if (detail) for (const item of $$('details', detail)) item.open ||= expanded.has(item.dataset.equationId);
}
function point(event, svg) {
  return new DOMPoint(event.clientX, event.clientY).matrixTransform(svg.getScreenCTM().inverse());
}
document.addEventListener('pointerdown', event => {
  const node = event.target.closest('.node');
  if (!node || !event.isPrimary || event.button !== 0) return;
  const svg = node.ownerSVGElement;
  const start = point(event, svg);
  dragging = {node, svg, start, x: +node.dataset.x, y: +node.dataset.y, id: event.pointerId, moved: false};
  node.setPointerCapture(event.pointerId);
});
document.addEventListener('pointermove', event => {
  if (dragging?.id !== event.pointerId) return;
  const {node, svg, start, x, y} = dragging;
  const p = point(event, svg), dx = p.x - start.x, dy = p.y - start.y;
  if (!dragging.moved && Math.hypot(dx, dy) < 4) return;
  dragging.moved = true;
  const rect = svg.viewBox.baseVal;
  setPosition(node, Math.max(96, Math.min(rect.width - 96, x + dx)),
    Math.max(34, Math.min(rect.height - 34, y + dy)));
  drawArrows();
});
function finishDrag(event) {
  if (dragging?.id !== event.pointerId) return;
  const {node, moved} = dragging;
  dragging = undefined;
  if (moved) {
    positions.set(node.dataset.node, [+node.dataset.x, +node.dataset.y]);
    save();
  } else if (event.type === 'pointerup') {
    inspect(node.dataset.node === selected ? undefined : node.dataset.node);
  }
}
document.addEventListener('pointerup', finishDrag);
document.addEventListener('pointercancel', finishDrag);
document.addEventListener('keydown', event => {
  const node = event.target.closest('.node');
  if (node && ['Enter', ' '].includes(event.key)) {
    event.preventDefault();
    inspect(node.dataset.node);
    $(`.inspector:not([hidden]) button`)?.focus();
  }
  if (event.key === 'Escape' && selected) closeInspector();
});
function closeInspector() {
  const node = $$('.node').find(el => el.dataset.node === selected);
  inspect();
  node?.focus();
}
document.addEventListener('click', event => {
  if (event.target.closest('[data-reset]')) {
    positions.clear();
    save();
    applyLayout();
  }
  if (event.target.closest('[data-close]')) closeInspector();
});
document.addEventListener('change', event => {
  if (event.target.id === 'step') location.search = '?step=' + event.target.value;
});
async function refresh() {
  const current = $('main');
  if (current.dataset.live !== 'true') return;
  try {
    const response = await fetch('/?fragment=1', {cache: 'no-store'});
    if (response.ok) {
      const doc = new DOMParser().parseFromString(await response.text(), 'text/html');
      const fresh = $('main', doc);
      if (fresh && !dragging && fresh.dataset.snapshot !== current.dataset.snapshot) {
        const panel = $('.inspector:not([hidden])', current);
        const expanded = new Set($$('details[open]', panel || current).map(el => el.dataset.equationId));
        const top = panel?.scrollTop || 0;
        current.replaceWith(fresh);
        applyLayout();
        inspect(selected, expanded);
        const detail = $('.inspector:not([hidden])');
        if (detail) detail.scrollTop = top;
      }
    }
  } catch {}
  setTimeout(refresh, 2000);
}
applyLayout();
setTimeout(refresh, 2000);
"""


def _layout(catalog):
    height = max(460, 100 * ((len(catalog) + 3) // 4))
    positions = {node: LAYOUT[node] for node in catalog if node in LAYOUT}
    for node in catalog:
        if node in positions:
            continue
        candidates = (
            (110 + (i * 233) % 781, 42 + (i * 137) % (height - 84)) for i in range(len(catalog) * 24 + 48)
        )
        positions[node] = max(
            candidates,
            key=lambda pos: min(
                (max(abs(pos[0] - x) / 205, abs(pos[1] - y) / 78) for x, y in positions.values()),
                default=0,
            ),
        )
    return positions, height


def _label(idea):
    return idea.get("label") or idea["text"]


def _graph(nodes, catalog, counts, best, current):
    positions, height = _layout(catalog)
    edges, cards = [], []
    for node, idea in nodes.items():
        x, y = positions[node]
        routes = idea["routes"]
        for i, route in enumerate(routes):
            if not all(p in nodes for p in route):
                continue
            label = escape(" + ".join(_label(nodes[p]) for p in route) + " → " + _label(idea))
            edges.append(
                f'<g class="route" data-child="{escape(node)}" data-offset="{40 * (i - (len(routes) - 1) / 2)}">'
                f"<title>{label}</title>"
            )
            marker = ' marker-end="url(#arrow)"'
            for parent in route:
                edges.append(f'<path data-parent="{escape(parent)}"{marker}/>')
            if len(route) > 1:
                edges.append(
                    f'<path data-out=""{marker}/><g class="joint"><circle r="12"/><text y="3">AND</text></g>'
                )
            edges.append("</g>")
        title = _label(idea)
        lines = wrap(title, width=29, max_lines=3, placeholder="…")
        labels = "".join(
            f'<text y="{13 * (i - (len(lines) - 1) / 2) - 6}">{escape(line)}</text>'
            for i, line in enumerate(lines)
        )
        count = counts[node]
        summary = f"{count} equation{'s' if count != 1 else ''}"
        metrics = _metrics_line(best.get(node))
        cards.append(
            f'<g class="node{" current" if node == current else ""}" data-node="{escape(node)}" '
            f'data-equations="{count}" data-home-x="{x}" data-home-y="{y}" '
            f'transform="translate({x},{y})" tabindex="0" role="button" '
            f'aria-label="{escape(title)}: {summary}; {metrics}">'
            f"<title>{escape(idea['text'])} {summary}. MSE is unpenalized and measured on held-out trials.</title>"
            '<rect width="192" height="68" x="-96" y="-34" rx="5"/>'
            f'{labels}<text class="sub" y="25">{metrics}</text></g>'
        )
    return (
        f'<svg class="graph" style="--graph-h:{height}px" viewBox="0 0 1000 {height}" '
        'role="group" aria-label="Draggable prerequisite graph">'
        '<defs><marker id="arrow" viewBox="0 0 8 8" refX="7" refY="4" markerWidth="6" markerHeight="6" '
        'orient="auto"><path d="M0 0L8 4L0 8Z" style="fill:context-stroke"/></marker></defs>'
        + "".join(edges + cards)
        + "</svg>"
    )


def _equation(candidate):
    if candidate.get("equation"):
        return candidate["equation"]
    proposal = candidate.get("proposal")
    if isinstance(proposal, dict) and candidate.get("status") in {"fitted", "duplicate", "fit_failed"}:
        return proposal.get("equation")
    return None


def _mode(event):
    legacy = {"root": "independent_root", "detour": "anomaly_detour"}
    fallback = "combination" if event.get("parents") else legacy.get(event.get("lane"), "single_idea")
    return MODES.get(event.get("mode", fallback), MODES[fallback])


def _score_label(metrics, reason=""):
    score = (metrics or {}).get("score")
    if isinstance(score, (float, int)):
        return f'<span title="Penalized exploration fit score; lower is better">Fit score: {score:.6g}</span>'
    return f"No fit score ({escape(reason)})" if reason else "No fit score"


def _metrics_line(metrics):
    if not metrics or not all(key in metrics for key in ("score", "mse", "parameters")):
        return "Score — · MSE — · params —"
    return f"Score {metrics['score']:.5g} · MSE {metrics['mse']:.5g} · {metrics['parameters']} params"


def _metrics_detail(metrics):
    if metrics and "mse" in metrics and "parameters" in metrics:
        train = metrics.get("training_mse")
        train_text = f" · Training MSE: {train:.6g}" if train is not None else ""
        return f"<p>Held-out MSE: {metrics['mse']:.6g}{train_text} · Free parameters: {metrics['parameters']}</p>"
    return ""


def _inspector(node, idea, probes, reference, baseline_metrics):
    seed = idea.get("equation") if node == BASELINE_ID else None
    cards = (
        [
            '<details class="probe" data-equation-id="seed">'
            f"<summary>Starting equation · {_score_label(baseline_metrics)}</summary>"
            f"<code>{escape(seed)}</code>{_metrics_detail(baseline_metrics)}</details>"
        ]
        if seed
        else []
    )
    for batch, event in probes:
        equations = []
        for i, candidate in enumerate(event.get("candidates", []), 1):
            equation = _equation(candidate)
            label = f"Equation {i}"
            if candidate.get("source") == "retry":
                position = candidate.get("replaces")
                label = (
                    f"Replacement for proposal {position}" if position is not None else f"Retry equation {i}"
                )
            if candidate.get("status") == "invalid":
                proposal = candidate.get("proposal")
                rejected = proposal.get("equation") if isinstance(proposal, dict) else None
                source = f"<code>{escape(rejected)}</code>" if isinstance(rejected, str) else ""
                reason = escape(candidate.get("reason_code") or "invalid")
                error = escape(candidate.get("error") or "Invalid proposal.")
                equations.append(
                    f'<details data-equation-id="{batch}-{i}"><summary>{label} · Invalid</summary>'
                    f"{source}<p>{reason}: {error}</p></details>"
                )
                continue
            if not equation:
                continue
            reason = {"duplicate": "duplicate", "fit_failed": "fit failed"}.get(candidate.get("status"), "")
            score = _score_label(candidate.get("metrics"), reason)
            error = candidate.get("error")
            equations.append(
                f'<details data-equation-id="{batch}-{i}"><summary>{label} · {score}</summary>'
                f"<code>{escape(equation)}</code>{_metrics_detail(candidate.get('metrics'))}"
                + (f"<p>{escape(error)}</p>" if error else "")
                + "</details>"
            )
        if event.get("error"):
            equations.append(f"<p>{escape(event['error'])}</p>")
        elif not equations:
            equations.append("<p>No equation recorded.</p>")
        cards.append(
            f'<div class="probe"><strong>Batch {batch} · {_mode(event)}</strong>{"".join(equations)}</div>'
        )
    if reference and not any(
        reference["equation"] == _equation(c) for _, e in probes for c in e.get("candidates", [])
    ):
        cards.append(
            f"<p>Reference equation · {_score_label(reference.get('exploration'))}<br>"
            f"<code>{escape(reference['equation'])}</code></p>"
        )
    history = "".join(cards) or "<p>No probes yet.</p>"
    return (
        f'<aside class="inspector" data-idea-detail="{escape(node)}" aria-label="Idea details" hidden>'
        '<button type="button" data-close aria-label="Close idea details">Close</button>'
        f"<h2>{escape(_label(idea))}</h2><p>{escape(idea['text'])}</p>"
        f"<small>{len(probes)} probe(s)</small>{history}</aside>"
    )


def _nav(active, theme="dark"):
    """The tab bar shared by the frontier and charts pages, with the theme switch."""
    links = (("frontier", "/", "Frontier"), ("charts", "/charts", "Charts"))
    other = "light" if theme == "dark" else "dark"
    toggle_label = "Light mode" if theme == "dark" else "Dark mode"
    return (
        '<nav class="tabs" aria-label="Views">'
        + "".join(
            f'<a class="{"active" if key == active else ""}" href="{href}">{label}</a>'
            for key, href, label in links
        )
        + f'<button type="button" data-theme-toggle="{other}">{toggle_label}</button></nav>'
    )


def _complexity_rows(wave):
    """Every distinct fitted equation in a wave with its complexity and held-out MSE."""
    rows, seen = [], set()
    for event in wave.get("episodes", []):
        for candidate in event.get("candidates", []):
            if candidate.get("status") != "fitted":
                continue
            proposal = candidate.get("proposal") or {}
            metrics = candidate.get("metrics") or {}
            text, initial = proposal.get("equation"), proposal.get("initial") or {}
            if not text or text in seen or metrics.get("mse") is None:
                continue
            seen.add(text)
            rows.append(
                {
                    "equation": text,
                    "mse": float(metrics["mse"]),
                    "parameters": len(initial),
                    "complexity": complexity(text, len(initial)),
                    "node": event.get("node"),
                }
            )
    return rows


def _dark(figure, title, height, theme="dark"):
    light = theme == "light"
    background = "#f5f7fa" if light else "#101721"
    foreground = "#1b2530" if light else "#edf4fc"
    muted = "#5b6b7c" if light else "#acbfd0"
    grid = "#e1e6ec" if light else "#263647"
    figure.update_layout(
        title=title,
        height=height,
        paper_bgcolor=background,
        plot_bgcolor=background,
        font={"color": foreground, "size": 11},
        margin={"l": 60, "r": 24, "t": 48, "b": 48},
        legend={"orientation": "h", "y": -0.18},
    )
    figure.update_xaxes(gridcolor=grid, zerolinecolor=grid, linecolor=muted, tickfont={"color": muted})
    figure.update_yaxes(gridcolor=grid, zerolinecolor=grid, linecolor=muted, tickfont={"color": muted})
    return figure


def _pareto_figure(wave, charts=None, theme="dark"):
    """MSE against complexity for every fitted equation, with the Pareto frontier and baselines."""
    import plotly.graph_objects as go

    rows = _complexity_rows(wave)
    front = pareto_front(rows)
    values = [row["mse"] for row in rows]
    baseline = (wave.get("baseline_exploration") or {}).get("mse")
    floor = min(values) - 0.002 if values else 0.0
    cap = (
        max(float(baseline) + 0.02, floor + 0.01)
        if baseline is not None
        else (sorted(values)[int(0.9 * (len(values) - 1))] if values else 1.0)
    )
    light = theme == "light"
    front_color = "#1b2530" if light else "#d7e3f0"
    shown = [row for row in rows if floor <= row["mse"] <= cap]
    above = [row for row in rows if row["mse"] > cap]
    below = [row for row in rows if row["mse"] < floor]
    figure = go.Figure()
    figure.add_trace(
        go.Scatter(
            x=[row["complexity"] for row in shown],
            y=[row["mse"] for row in shown],
            mode="markers",
            name=f"{len(rows)} fitted equations",
            marker={"size": 5, "color": "#2f6f9f", "opacity": 0.55},
        )
    )
    for rows_out, y, symbol, label in (
        (above, cap, "triangle-up", f"{len(above)} worse than {cap:.2f}"),
        (below, floor, "triangle-down", f"{len(below)} better than {floor:.2f}"),
    ):
        if rows_out:
            figure.add_trace(
                go.Scatter(
                    x=[row["complexity"] for row in rows_out],
                    y=[y] * len(rows_out),
                    mode="markers",
                    name=label,
                    marker={"size": 6, "color": "#2f6f9f", "opacity": 0.4, "symbol": symbol},
                )
            )
    visible_front = [row for row in front if floor <= row["mse"] <= cap]
    figure.add_trace(
        go.Scatter(
            x=[row["complexity"] for row in visible_front],
            y=[row["mse"] for row in visible_front],
            mode="lines+markers",
            name=f"Pareto frontier ({len(front)})",
            line={"color": front_color, "dash": "dash", "shape": "hv"},
            marker={"size": 7, "color": front_color},
        )
    )
    edgar = (charts or {}).get("edgar_mse")
    if baseline is not None:
        figure.add_hline(
            y=float(baseline),
            line={"color": "#2f6f9f", "dash": "dot"},
            annotation_text=f"double Gaussian {float(baseline):.4f}",
            annotation_position="top left",
        )
    if edgar is not None:
        figure.add_hline(
            y=float(edgar),
            line={"color": "#c2413b", "dash": "dash"},
            annotation_text=f"EDGAR paper model {float(edgar):.4f}",
            annotation_position="bottom left",
        )
    outline = "#1b2530" if light else "#edf4fc"
    reference = charts or {}
    for label, x, y, symbol, color, size in (
        (
            "double Gaussian",
            reference.get("double_gaussian_complexity"),
            baseline,
            "diamond",
            "#2f6f9f",
            15,
        ),
        ("EDGAR paper model", reference.get("edgar_complexity"), edgar, "star", "#c2413b", 19),
    ):
        if x is None or y is None:
            continue
        figure.add_trace(
            go.Scatter(
                x=[x],
                y=[float(y)],
                mode="markers",
                name=label,
                marker={
                    "size": size,
                    "symbol": symbol,
                    "color": color,
                    "line": {"width": 1, "color": outline},
                },
            )
        )
    _dark(figure, f"MSE from {floor:.3f} to {cap:.2f}, perfect at the top", 480, theme)
    figure.update_xaxes(title="complexity  X.YYY = parameters . extra structure")
    figure.update_yaxes(title="held-out MSE", range=[cap, floor])
    return figure


def _grid_figure(charts, theme="dark"):
    """The five chosen neurons in columns, every Pareto equation and baseline in rows."""
    import plotly.graph_objects as go
    from plotly.subplots import make_subplots

    neurons, rows = charts["neurons"], charts["rows"]
    titles = [
        f"{rows[row]['name']} · N{neurons[column]}"
        if column == 0
        else (f"Neuron {neurons[column]}" if row == 0 else "")
        for row in range(len(rows))
        for column in range(len(neurons))
    ]
    figure = make_subplots(
        rows=len(rows),
        cols=len(neurons),
        subplot_titles=titles,
        shared_xaxes=True,
        vertical_spacing=0.03,
        horizontal_spacing=0.02,
    )
    for row_index, row in enumerate(rows, 1):
        for column in range(len(neurons)):
            observed = charts["observed"][column]
            figure.add_trace(
                go.Scatter(
                    x=observed["x"],
                    y=observed["y"],
                    mode="markers",
                    marker={"size": 3, "color": "#637b9b", "opacity": 0.35},
                    showlegend=False,
                    hoverinfo="skip",
                ),
                row=row_index,
                col=column + 1,
            )
            figure.add_trace(
                go.Scatter(
                    x=charts["grid_x"],
                    y=row["curves"][column],
                    mode="lines",
                    line={"color": row["color"], "width": 1.5},
                    showlegend=False,
                    name=row.get("equation", ""),
                    hovertemplate="%{fullData.name}<extra></extra>",
                ),
                row=row_index,
                col=column + 1,
            )
    _dark(figure, "Neuron grid: every Pareto equation and both baselines", 150 * len(rows) + 100, theme)
    figure.update_xaxes(range=[0, 360], tickvals=[0, 180, 360], tickfont={"size": 8})
    figure.update_yaxes(showticklabels=False)
    for annotation in figure.layout.annotations:
        annotation.font.size = 9
    return figure


def _chart_html(figures, plotly_js="/plotly.js", note="", theme="dark"):
    """A page of Plotly figures, the Pareto scatter first."""
    import plotly.io as pio

    divs = (
        "".join(
            f'<section class="chart">{pio.to_html(figure, full_html=False, include_plotlyjs=False, config={"displaylogo": False})}</section>'
            for figure in figures
        )
        + note
    )
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f"<title>Frontier charts</title><style>{STYLE}</style>"
        f'<script src="{escape(plotly_js)}"></script></head><body class="{theme}"><main>'
        f"<h1>Knowledge frontier</h1>{_nav('charts', theme)}{divs}</main>"
        f"<script>{THEME_SCRIPT}</script></body></html>"
    )


def render_charts(wave, charts=None, *, snapshot="", layout="", plotly_js="/plotly.js", theme="dark"):
    """The charts tab: the Pareto scatter first, then the neuron grid when its data exists."""
    figures = [_pareto_figure(wave, charts, theme)]
    note = ""
    if charts:
        figures.append(_grid_figure(charts, theme))
    else:
        note = (
            '<p class="chart">Neuron grid not built yet. Run scripts/pareto_grid.py against the '
            "recording to write charts.json beside the run's wave.json.</p>"
        )
    return _chart_html(figures, plotly_js, note, theme)


def render(wave, step=None, *, fragment=False, snapshot="", layout="", theme="dark"):
    """Render the latest state or replay a completed batch prefix."""
    total = len(wave.get("episodes", []))
    index = total if step is None else min(max(0, step), total)
    episodes = wave.get("episodes", [])[:index]
    live = step is None or not wave
    status = wave.get("status", "waiting")
    final = live and status == "complete"
    graph = {idea["node"]: idea for idea in wave.get("graph", [])} if wave else {BASELINE_ID: baseline_node()}
    nodes = {node: idea for node, idea in graph.items() if idea.get("introduced_at", 0) <= index}
    catalog = {idea["node"]: idea for idea in wave.get("idea_catalog", [])} | graph
    active = wave.get("active_probe") if live else None
    if active and (idea := active.get("idea")):
        nodes[idea["node"]] = catalog[idea["node"]] = idea
    probes = defaultdict(list)
    best = {}
    for batch, event in enumerate(episodes, 1):
        node = event["node"]
        probes[node].append((batch, event))
        for candidate in event.get("candidates", []):
            metrics = candidate.get("metrics")
            if (
                metrics
                and candidate.get("status") == "fitted"
                and (node not in best or metrics["score"] < best[node]["score"])
            ):
                best[node] = metrics
    counts = Counter(
        event["node"]
        for event in episodes
        for candidate in event.get("candidates", [])
        if candidate.get("status") in {"fitted", "fit_failed"} and _equation(candidate)
    )
    if nodes.get(BASELINE_ID, {}).get("equation"):
        counts[BASELINE_ID] = 1
        if wave.get("baseline_exploration"):
            best[BASELINE_ID] = wave["baseline_exploration"]
    selected = active or (episodes[-1] if episodes else {})
    current = selected.get("node", "")
    planned = wave.get("planned_batches", total) if live else total
    progress = f"Batch {index} / {planned}" if planned else f"Batch {index}"
    bar = f'<div class="bar"><strong>{progress}</strong>'
    bar += f'<span class="pill">{escape(status.replace("_", " ")) if live else "replay"}</span>'
    if wave and catalog:
        for target, label in ((0, "Start"), (index - 1, "Previous"), (index + 1, "Next")):
            if 0 <= target <= total and target != index:
                bar += f'<a href="?step={target}">{label}</a>'
        bar += (
            f'<input id="step" aria-label="Replay batch" type="range" min="0" max="{total}" value="{index}">'
            f'<a class="{"active" if live else ""}" href="/">Live / latest</a>'
        )
    if nodes:
        bar += '<button type="button" data-reset>Reset layout</button>'
    if current in catalog or current:
        label = escape(_label(catalog[current]) if current in catalog else selected.get("label", "New idea"))
        lead = f"Running batch {active['batch']}" if active else "Latest probe"
        focus = f"{lead}: <strong>{label}</strong> · {_mode(selected)}"
        if selected.get("error"):
            focus += f" · {escape(selected['error'])}"
    else:
        focus = "Waiting for the first batch."
    content = f"<p>{focus}</p>"
    if nodes:
        shortlist = wave.get("shortlist", {}) if final else {}
        inspectors = "".join(
            _inspector(node, idea, probes[node], shortlist.get(node), wave.get("baseline_exploration"))
            for node, idea in nodes.items()
        )
        graph = _graph(nodes, catalog, counts, best, current)
        content += (
            f'<section class="graph-shell">{graph}{inspectors}</section>'
            "<small>Click a node for probes and equations · Drag to move · AND requires every parent fit</small>"
        )
    replay_note = wave.get("replay_note")
    note = f'<p role="note">{escape(replay_note)}</p>' if replay_note else ""
    main = (
        f'<main data-live="{str(live).lower()}" data-snapshot="{escape(snapshot)}" data-layout="{escape(layout)}">'
        f"<h1>Knowledge frontier</h1>{_nav('frontier', theme)}"
        f"{note}{bar}</div>{content}</main>"
    )
    if fragment:
        return main
    return (
        '<!doctype html><html lang="en"><head><meta charset="utf-8">'
        '<meta name="viewport" content="width=device-width, initial-scale=1">'
        f'<title>Knowledge frontier</title><style>{STYLE}</style></head><body class="{theme}">{main}'
        f"<script>{SCRIPT}</script><script>{THEME_SCRIPT}</script></body></html>"
    )


def serve(args):
    """Bind to loopback and serve only the chosen wave, even before it exists."""
    path = args.run if args.run.suffix == ".json" else args.run / "wave.json"
    layout = sha256(os.fsencode(path.resolve())).hexdigest()[:16]

    class Handler(BaseHTTPRequestHandler):
        def _send(self, content, content_type, cache="no-store"):
            self.send_response(200)
            self.send_header("Content-Type", content_type)
            self.send_header("Content-Length", str(len(content)))
            self.send_header("Cache-Control", cache)
            self.end_headers()
            self.wfile.write(content)

        def do_GET(self):
            url = urlsplit(self.path)
            if url.path == "/plotly.js":
                from plotly.offline import get_plotlyjs

                self._send(
                    get_plotlyjs().encode(),
                    "application/javascript; charset=utf-8",
                    cache="max-age=3600",
                )
                return
            if url.path not in ("/", "/charts"):
                self.send_error(404)
                return
            query = parse_qs(url.query)
            try:
                step = int(query["step"][0]) if "step" in query else None
            except ValueError:
                self.send_error(400, "Invalid batch number")
                return
            try:
                with path.open("rb") as stream:
                    stat = os.fstat(stream.fileno())
                    snapshot = f"{stat.st_ino}-{stat.st_mtime_ns}"
                    wave = json.load(stream)
            except FileNotFoundError:
                wave, snapshot = {}, "waiting"
            except (OSError, ValueError):
                self.send_error(503, "Wave snapshot unavailable")
                return
            theme = "light" if query.get("theme", ["dark"])[0] == "light" else "dark"
            if url.path == "/charts":
                charts = None
                charts_path = path.parent / "charts.json"
                if charts_path.is_file():
                    try:
                        charts = json.loads(charts_path.read_text())
                    except (OSError, ValueError):
                        charts = None
                content = render_charts(wave, charts, snapshot=snapshot, layout=layout, theme=theme).encode()
            else:
                content = render(
                    wave, step, fragment="fragment" in query, snapshot=snapshot, layout=layout, theme=theme
                ).encode()
            self._send(content, "text/html; charset=utf-8")

        def log_message(self, format, *args):
            pass

    with ThreadingHTTPServer(("127.0.0.1", args.port), Handler) as server:
        print(f"http://127.0.0.1:{server.server_port}/", flush=True)
        with suppress(KeyboardInterrupt):
            server.serve_forever()
