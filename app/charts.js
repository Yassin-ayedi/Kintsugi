"use strict";
/* Tooltip, line chart and grouped bar chart, drawn as SVG. */
const tip = $("#tip");
function showTip(event, html) {
  tip.innerHTML = html; tip.hidden = false;
  const box = tip.getBoundingClientRect();
  let x = event.clientX + 14, y = event.clientY + 14;
  if (x + box.width > innerWidth - 4) x = event.clientX - box.width - 14;
  if (y + box.height > innerHeight - 4) y = event.clientY - box.height - 14;
  tip.style.left = x + "px"; tip.style.top = y + "px";
}
function hideTip() { tip.hidden = true; }
const tipRow = (color, name, value) => `<div><i style="background:${color}"></i>${esc(name)}<span>${value}</span></div>`;

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count || 1, mag = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 2.5, 5, 10].map(k => k * mag).find(s => s >= raw);
  const values = [];
  for (let v = Math.ceil(lo / step) * step; v <= hi + step * 1e-6; v += step) values.push(v);
  let digits = 0;
  while (digits < 4 && Math.abs(step * 10 ** digits - Math.round(step * 10 ** digits)) > 1e-6) digits++;
  return { values, digits };
}
const shortStep = v => v >= 1000 ? +(v / 1000).toFixed(1) + "k" : String(Math.round(v));

function lineChart(box, { steps, series, xMax, best = -1 }) {
  const W = box.clientWidth, H = box.clientHeight;
  if (!W || !steps.length) { box.innerHTML = '<div class="empty">waiting for an evaluation</div>'; return; }
  const m = { l: 40, r: 10, t: 8, b: 19 };
  const all = series.flatMap(s => s.values).filter(v => v != null);
  let lo = Math.min(...all), hi = Math.max(...all);
  const pad = (hi - lo) * .14 || Math.abs(hi) * .05 || 1;
  lo -= pad; hi += pad;
  const X = v => m.l + v / (xMax || 1) * (W - m.l - m.r);
  const Y = v => m.t + (hi - v) / (hi - lo) * (H - m.t - m.b);
  const y = ticks(lo, hi, 4);
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (const v of y.values) svg += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${m.l - 5}" y="${Y(v) + 3.5}" text-anchor="end">${v.toFixed(y.digits)}</text>`;
  svg += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${H - m.b}" y2="${H - m.b}"/>`;
  for (const [v, anchor] of [[0, "start"], [xMax / 2, "middle"], [xMax, "end"]])
    svg += `<text class="tick" x="${X(v)}" y="${H - 5}" text-anchor="${anchor}">${anchor === "end" ? "step " : ""}${shortStep(v)}</text>`;
  for (const s of series) {
    const points = steps.map((st, i) => s.values[i] == null ? null : `${X(st).toFixed(1)},${Y(s.values[i]).toFixed(1)}`).filter(Boolean);
    svg += `<polyline points="${points.join(" ")}" fill="none" stroke="${s.color}" stroke-width="2" stroke-linejoin="round"${s.dash ? ' stroke-dasharray="6 4"' : ""}/>`;
    if (points.length === 1) { const [px, py] = points[0].split(","); svg += `<circle cx="${px}" cy="${py}" r="3" fill="${s.color}"/>`; }
  }
  if (best >= 0 && series[0].values[best] != null)
    svg += `<circle cx="${X(steps[best])}" cy="${Y(series[0].values[best])}" r="4.5" fill="${css("--panel")}" stroke="${series[0].color}" stroke-width="2"/>`;
  svg += `<line class="cross" y1="${m.t}" y2="${H - m.b}"/></svg>`;
  box.innerHTML = svg;
  const el = box.firstChild, cross = el.querySelector(".cross");
  el.onmousemove = e => {
    const px = e.clientX - el.getBoundingClientRect().left;
    let k = 0;
    steps.forEach((st, i) => { if (Math.abs(X(st) - px) < Math.abs(X(steps[k]) - px)) k = i; });
    cross.setAttribute("x1", X(steps[k])); cross.setAttribute("x2", X(steps[k])); cross.style.visibility = "visible";
    showTip(e, `<b>step ${int(steps[k])}</b>` + series.map(s => tipRow(s.color, s.name, num(s.values[k], 3))).join(""));
  };
  el.onmouseleave = () => { cross.style.visibility = "hidden"; hideTip(); };
}

/* labels: [[first line, second line], ...]; series: [{name, color, values}] */
function barChart(box, labels, series, { barMax = 14, values: showValues = false } = {}) {
  const W = box.clientWidth, H = box.clientHeight;
  if (!W) return;
  const m = { l: 32, r: 6, t: showValues ? 16 : 8, b: 30 };
  const hi = Math.max(...series.flatMap(s => s.values)) * 1.1 || 1;
  const Y = v => m.t + (1 - v / hi) * (H - m.t - m.b);
  const group = (W - m.l - m.r) / labels.length;
  const bar = Math.max(3, Math.min(barMax, (group - 8) / series.length - 2));
  const y = ticks(0, hi, 3);
  let svg = `<svg width="${W}" height="${H}" viewBox="0 0 ${W} ${H}">`;
  for (const v of y.values) svg += `<line class="grid" x1="${m.l}" x2="${W - m.r}" y1="${Y(v)}" y2="${Y(v)}"/><text class="tick" x="${m.l - 5}" y="${Y(v) + 3.5}" text-anchor="end">${v.toFixed(y.digits)}</text>`;
  labels.forEach((label, i) => {
    const left = m.l + i * group + (group - series.length * (bar + 2) + 2) / 2, base = Y(0);
    series.forEach((s, j) => {
      const x = left + j * (bar + 2), top = Y(s.values[i]), r = Math.max(0, Math.min(3, base - top, bar / 2));
      svg += `<path fill="${s.color}" d="M${x},${base}V${top + r}Q${x},${top} ${x + r},${top}H${x + bar - r}Q${x + bar},${top} ${x + bar},${top + r}V${base}Z"/>`;
      if (showValues) svg += `<text class="tick" x="${x + bar / 2}" y="${top - 4}" text-anchor="middle">${num(s.values[i])}</text>`;
    });
    const mid = m.l + (i + .5) * group;
    svg += `<text class="tick" x="${mid}" y="${H - 17}" text-anchor="middle">${esc(label[0])}</text><text class="tick" x="${mid}" y="${H - 5}" text-anchor="middle">${esc(label[1])}</text>`;
    svg += `<rect data-i="${i}" x="${m.l + i * group}" y="${m.t}" width="${group}" height="${H - m.t - m.b}" fill="transparent"/>`;
  });
  svg += `<line class="axis" x1="${m.l}" x2="${W - m.r}" y1="${Y(0)}" y2="${Y(0)}"/></svg>`;
  box.innerHTML = svg;
  box.querySelectorAll("rect").forEach(r => {
    const i = +r.dataset.i;
    r.onmousemove = e => showTip(e, `<b>${esc(labels[i].join(" "))}</b>` + series.map(s => tipRow(s.color, s.name, num(s.values[i]) + " Å")).join(""));
    r.onmouseleave = hideTip;
  });
}
