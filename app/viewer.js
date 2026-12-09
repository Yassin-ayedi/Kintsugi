"use strict";
/* Orthographic Cα viewer (so the scale bar is exact): the known chain as a smooth
   tube on a light background, the hidden stretch as colored traces. Shared by the
   Explorer and the Training tab, with the sequence strip the Training tab uses. */
const add = (a, b) => [a[0] + b[0], a[1] + b[1], a[2] + b[2]];
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
const dist = (a, b) => Math.hypot(...sub(a, b));
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];
const apply = (M, p) => [dot(M[0], p), dot(M[1], p), dot(M[2], p)];
const times = (A, B) => A.map(row => [0, 1, 2].map(j => row[0] * B[0][j] + row[1] * B[1][j] + row[2] * B[2][j]));
const centroid = pts => pts.reduce(add, [0, 0, 0]).map(v => v / pts.length);
/* point at t (0..1) of the smooth curve between p1 and p2 (Catmull-Rom) */
const spline = (p0, p1, p2, p3, t) => [0, 1, 2].map(k => .5 * (2 * p1[k] + (p2[k] - p0[k]) * t
  + (2 * p0[k] - 5 * p1[k] + 4 * p2[k] - p3[k]) * t * t + (3 * p1[k] - p0[k] - 3 * p2[k] + p3[k]) * t * t * t));
const TUBE = { H: 1.15, E: .9, "-": .45 };            /* width in Å by structure type */

function principalAxes(points) {      /* Jacobi eigenvectors of the 3x3 covariance */
  const c = centroid(points), A = [[0, 0, 0], [0, 0, 0], [0, 0, 0]], V = [[1, 0, 0], [0, 1, 0], [0, 0, 1]];
  for (const p of points) { const d = sub(p, c); for (let i = 0; i < 3; i++) for (let j = 0; j < 3; j++) A[i][j] += d[i] * d[j]; }
  for (let sweep = 0; sweep < 30; sweep++) for (const [p, q] of [[0, 1], [0, 2], [1, 2]]) {
    if (Math.abs(A[p][q]) < 1e-10) continue;
    const t = .5 * Math.atan2(2 * A[p][q], A[q][q] - A[p][p]), co = Math.cos(t), si = Math.sin(t);
    for (const X of [A, V]) for (let k = 0; k < 3; k++) { const a = X[k][p], b = X[k][q]; X[k][p] = co * a - si * b; X[k][q] = si * a + co * b; }
    for (let k = 0; k < 3; k++) { const a = A[p][k], b = A[q][k]; A[p][k] = co * a - si * b; A[q][k] = si * a + co * b; }
  }
  const order = [0, 1, 2].sort((i, j) => A[j][j] - A[i][i]);
  const first = [V[0][order[0]], V[1][order[0]], V[2][order[0]]];
  const second = [V[0][order[1]], V[1][order[1]], V[2][order[1]]];
  return [first, second, cross(first, second)];
}

/* region: {truth (all residues), hidden, line, prediction, repair?, sequence,
   structure, seq_ids}.  traces(region) lists what to draw on the hidden stretch:
   {points, color, width, radius, dash, name} */
function MolViewer(canvas, traces) {
  const ctx = canvas.getContext("2d");
  const view = { M: [[1, 0, 0], [0, 1, 0], [0, 0, 1]], center: [0, 0, 0], radius: 10, zoom: 1, mode: "region" };
  let region = null, hits = [], drag = null;
  const bounds = () => [region.hidden[0] - 1, region.hidden[region.hidden.length - 1] + 1];

  function frame(orient) {
    if (!region) return;
    const [a, b] = bounds();
    const points = view.mode === "chain" ? region.truth
      : [...region.truth.slice(Math.max(0, a - 2), b + 3), ...region.line, ...region.prediction, ...(region.repair || [])];
    view.center = centroid(points);
    view.radius = Math.max(...points.map(p => dist(p, view.center))) + 1.2;
    view.zoom = 1;
    if (orient) view.M = principalAxes(points);
    /* fit width and height separately, so a long flat region fills a wide view */
    const flat = points.map(p => apply(view.M, sub(p, view.center)));
    view.half = [0, 1].map(k => Math.max(6.5, ...flat.map(q => Math.abs(q[k]))) + 3);
    draw();
  }

  function draw() {
    const w = canvas.clientWidth, h = canvas.clientHeight, ratio = devicePixelRatio || 1;
    if (!w) return;
    if (canvas.width !== Math.round(w * ratio) || canvas.height !== Math.round(h * ratio)) { canvas.width = Math.round(w * ratio); canvas.height = Math.round(h * ratio); }
    ctx.setTransform(ratio, 0, 0, ratio, 0, 0);
    ctx.clearRect(0, 0, w, h);
    hits = [];
    const ink = css("--ink"), halo = css("--v-bg");
    if (!region) { ctx.fillStyle = css("--muted"); ctx.font = "13px sans-serif"; ctx.textAlign = "center"; ctx.fillText("loading the structure", w / 2, h / 2); return; }
    const scale = Math.min(w / (2 * view.half[0]), h / (2 * view.half[1])) * view.zoom;
    const project = p => { const q = apply(view.M, sub(p, view.center)); return { x: w / 2 + q[0] * scale, y: h / 2 - q[1] * scale, z: q[2] }; };
    const items = [], hidden = new Set(region.hidden), [a, b] = bounds(), truth = region.truth, last = truth.length - 1;
    const segment = (p, q, color, width, dash) => { const A = project(p), B = project(q); items.push({ kind: "seg", A, B, z: (A.z + B.z) / 2 + .02, color, width, dash }); };
    /* balls are sorted a little forward so their own bonds do not paint over them */
    const ball = (p, color, radius, k, label) => { const P = project(p); items.push({ kind: "ball", P, z: P.z + 1.9, color, radius, label }); if (k != null) hits.push({ x: P.x, y: P.y, k }); };

    for (let i = 0; i < last; i++) {                    /* known chain */
      if (hidden.has(i) || hidden.has(i + 1)) continue;
      const kind = region.structure[i] === region.structure[i + 1] ? region.structure[i] : "-";
      const four = [truth[Math.max(0, i - 1)], truth[i], truth[i + 1], truth[Math.min(last, i + 2)]];
      const points = Array.from({ length: 7 }, (_, j) => project(spline(...four, j / 6)));
      /* in the region view, chain far from the hidden stretch is drawn pale */
      const faded = view.mode === "region" && (i + 1 < a - 4 || i > b + 4);
      /* pale context is always painted first, so it never covers the hidden stretch */
      items.push({ kind: "tube", points, z: points[3].z - (faded ? 1e6 : 0), width: TUBE[kind] || TUBE["-"], faded });
    }
    for (const t of traces(region)) {
      const path = [truth[a], ...t.points, truth[b]];
      for (let i = 0; i < path.length - 1; i++) segment(path[i], path[i + 1], t.color, t.width, t.dash);
      t.points.forEach((p, k) => ball(p, t.color, t.radius, k));
    }
    for (const i of [a, b]) ball(truth[i], ink, .5, null, region.sequence[i] + region.seq_ids[i]);

    items.sort((p, q) => p.z - q.z);
    const stroke = (points, color, width, cap) => {
      ctx.strokeStyle = color; ctx.lineWidth = width; ctx.lineCap = cap; ctx.beginPath();
      points.forEach((p, i) => i ? ctx.lineTo(p.x, p.y) : ctx.moveTo(p.x, p.y)); ctx.stroke();
    };
    ctx.lineJoin = "round";
    for (const it of items) {
      ctx.setLineDash([]);
      if (it.kind === "tube") {
        const width = Math.max(1.5, it.width * scale);
        if (it.faded) { stroke(it.points, css("--v-faded-edge"), width * .45 + 1.5, "butt"); stroke(it.points, css("--v-faded"), width * .45, "round"); continue; }
        stroke(it.points, css("--v-edge"), width + 2.4, "butt");
        stroke(it.points, css("--v-fill"), width, "round");
        stroke(it.points, css("--v-shine"), width * .3, "round");
      } else if (it.kind === "seg") {
        const width = Math.max(1.5, it.width * scale);
        if (it.dash) {
          ctx.setLineDash(it.dash === "dashed" ? [Math.max(5, width * 1.9), Math.max(4, width * 1.2)] : [Math.max(1.5, width * .5), Math.max(4, width * 1.5)]);
          stroke([it.A, it.B], it.color, width, it.dash === "dashed" ? "butt" : "round");
        } else { stroke([it.A, it.B], halo, width + 2.5, "round"); stroke([it.A, it.B], it.color, width, "round"); }
      } else {
        const r = Math.max(2.5, it.radius * scale);
        ctx.beginPath(); ctx.arc(it.P.x, it.P.y, r, 0, 7); ctx.fillStyle = it.color; ctx.fill();
        const shade = ctx.createRadialGradient(it.P.x - r * .35, it.P.y - r * .4, r * .05, it.P.x, it.P.y, r);
        shade.addColorStop(0, "rgba(255,255,255,.65)"); shade.addColorStop(.5, "rgba(255,255,255,0)"); shade.addColorStop(1, "rgba(0,0,0,.28)");
        ctx.fillStyle = shade; ctx.fill();
      }
    }
    ctx.setLineDash([]);
    const mono = css("--mono");
    ctx.font = "600 12px " + mono; ctx.textAlign = "center";
    for (const it of items) if (it.label) { ctx.lineWidth = 4; ctx.strokeStyle = halo; ctx.strokeText(it.label, it.P.x, it.P.y - 12); ctx.fillStyle = ink; ctx.fillText(it.label, it.P.x, it.P.y - 12); }

    /* scale bar and axis triad */
    const length = [20, 10, 5, 2, 1].find(v => v * scale <= w * .3) || 1, y = h - 14;
    ctx.strokeStyle = ink; ctx.lineWidth = 1.5; ctx.lineCap = "butt"; ctx.beginPath();
    ctx.moveTo(14, y - 5); ctx.lineTo(14, y + 5); ctx.moveTo(14, y); ctx.lineTo(14 + length * scale, y); ctx.moveTo(14 + length * scale, y - 5); ctx.lineTo(14 + length * scale, y + 5); ctx.stroke();
    ctx.font = "11px " + mono; ctx.fillStyle = ink; ctx.fillText(length + " Å", 14 + length * scale / 2, y - 7);
    [["x", "#c2453b"], ["y", "#17803d"], ["z", "#1b5e9e"]].forEach(([name, color], i) => {
      const v = [view.M[0][i], view.M[1][i]], ox = w - 40, oy = h - 38;
      ctx.strokeStyle = color; ctx.lineWidth = 2; ctx.beginPath(); ctx.moveTo(ox, oy); ctx.lineTo(ox + v[0] * 22, oy - v[1] * 22); ctx.stroke();
      ctx.fillStyle = color; ctx.fillText(name, ox + v[0] * 31, oy - v[1] * 31 + 4);
    });
  }

  canvas.addEventListener("pointerdown", e => { drag = { x: e.clientX, y: e.clientY }; canvas.setPointerCapture(e.pointerId); hideTip(); });
  canvas.addEventListener("pointermove", e => {
    if (drag) {
      const ay = (e.clientX - drag.x) * .008, ax = (e.clientY - drag.y) * .008;
      const ry = [[Math.cos(ay), 0, Math.sin(ay)], [0, 1, 0], [-Math.sin(ay), 0, Math.cos(ay)]];
      const rx = [[1, 0, 0], [0, Math.cos(ax), -Math.sin(ax)], [0, Math.sin(ax), Math.cos(ax)]];
      view.M = times(rx, times(ry, view.M)); drag = { x: e.clientX, y: e.clientY }; draw(); return;
    }
    const box = canvas.getBoundingClientRect(), x = e.clientX - box.left, y = e.clientY - box.top;
    const hit = hits.map(p => ({ ...p, d: Math.hypot(p.x - x, p.y - y) })).sort((p, q) => p.d - q.d)[0];
    if (!region || !hit || hit.d > 9) { hideTip(); return; }
    const i = region.hidden[hit.k];
    showTip(e, `<b>${region.sequence[i]}${region.seq_ids[i]}</b> (hidden)` + traces(region).filter(t => t.name !== "true position")
      .map(t => tipRow(t.color, t.name + " error", num(dist(t.points[hit.k], region.truth[i])) + " Å")).join(""));
  });
  canvas.addEventListener("pointerup", () => { drag = null; });
  canvas.addEventListener("pointercancel", () => { drag = null; });
  canvas.addEventListener("pointerleave", hideTip);
  canvas.addEventListener("wheel", e => { e.preventDefault(); view.zoom = Math.max(.3, Math.min(8, view.zoom * (e.deltaY < 0 ? 1.12 : .89))); draw(); }, { passive: false });
  canvas.addEventListener("dblclick", () => frame(true));

  return {
    show(next, orient) { region = next; if (next) frame(orient); else draw(); },
    setMode(mode) { view.mode = mode; frame(true); },
    draw,
  };
}

/* the colored parts of a hidden stretch, filtered by the checkboxes */
function hiddenTraces(region, show) {
  const list = [];
  if (show.line) list.push({ name: "straight line", points: region.line, color: css("--line"), width: .17, radius: .3, dash: "dashed" });
  if (show.repair && region.repair) list.push({ name: "geometry repair", points: region.repair, color: css("--repair"), width: .2, radius: .32, dash: "dotted" });
  if (show.truth) list.push({ name: "true position", points: region.hidden.map(i => region.truth[i]), color: css("--truth"), width: .36, radius: .52 });
  if (show.model) list.push({ name: "model", points: region.prediction, color: css("--model"), width: .31, radius: .47 });
  return list;
}

/* One-letter sequence in blocks of ten, with a structure bar under each letter. */
function renderSequence(strip, protein, hidden) {
  let html = "";
  for (let start = 0; start < protein.sequence.length; start += 10) {
    html += `<div class="block"><span class="n">${protein.seq_ids[start]}</span><span class="letters">`;
    for (let i = start; i < Math.min(start + 10, protein.sequence.length); i++) {
      const kind = protein.structure[i] === "H" ? "H" : protein.structure[i] === "E" ? "E" : "L";
      html += `<span class="res ${kind}${hidden.has(i) ? " hid" : ""}" title="${protein.sequence[i]}${protein.seq_ids[i]}">${protein.sequence[i]}</span>`;
    }
    html += "</span></div>";
  }
  strip.innerHTML = html;
  const mark = strip.querySelector(".hid");
  if (mark) strip.scrollTop = Math.max(0, mark.closest(".block").offsetTop - strip.offsetTop - 1);
}
