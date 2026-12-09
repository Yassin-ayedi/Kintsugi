"use strict";
/* Explorer tab, track-browser layout: a 3D view with the scores beside it, and
   tracks along the sequence underneath. The hidden stretch is chosen on the
   tracks. Test proteins are refused by the server. */
const explorer = (() => {
  const SPANS = [30, 54, 90, Infinity];                 /* residues shown in the tracks */
  const X = { list: [], protein: null, start: 1, length: 8, seed: 0, result: null, contacts: null,
    token: 0, from: 0, zoom: 1, drag: null, loaded: false, wanted: null, geometry: null };
  const shown = () => ({ truth: $("#xTruth").checked, model: $("#xModel").checked, line: $("#xLine").checked, repair: $("#xRepair").checked });
  const viewer = MolViewer($("#xMol"), region => hiddenTraces(region, shown()));
  const svg = $("#xTracks");
  const size = () => X.protein.sequence.length;
  const span = () => Math.min(SPANS[X.zoom], size());
  const clampStart = s => Math.max(1, Math.min(s, size() - X.length - 1));
  const clampFrom = f => Math.max(0, Math.min(f, size() - span()));
  const centreWindow = () => { X.from = clampFrom(Math.round(X.start + X.length / 2 - span() / 2)); };
  const residues = (a, b) => `${X.protein.seq_ids[a]}–${X.protein.seq_ids[b]}`;
  /* the result belongs to the stretch on screen, not to an earlier choice */
  const current = () => X.result && X.result.entry === X.protein.entry && X.result.start_index === X.start
    && X.result.length === X.length && X.result.seed === X.seed ? X.result : null;
  const say = text => { $("#xReadout").textContent = text; };

  async function load() {
    X.loaded = true;
    try {
      const [data, results] = await Promise.all([getJSON("/api/proteins"), getJSON("/api/results")]);
      X.list = data.proteins;
      X.seed = data.seeds[0] ?? 0;
      $("#xSeed").innerHTML = data.seeds.map(s => `<option value="${s}">${s}</option>`).join("");
      $("#xLength").innerHTML = Array.from({ length: 9 }, (_, k) => `<option${k + 4 === X.length ? " selected" : ""}>${k + 4}</option>`).join("");
      const group = (label, split) => `<optgroup label="${label}">` + X.list.filter(p => p.split === split)
        .map(p => `<option value="${esc(p.entry)}"${split === "test" ? " disabled" : ""}>${esc(p.entry)} · ${p.residues} residues${split === "test" ? " · locked" : ""}</option>`).join("") + "</optgroup>";
      $("#xProtein").innerHTML = group("Validation", "validation") + group("Training: the model learned from these", "train") + group("Test: locked", "test");
      renderValidation(results.summary);
      /* opens on the validation stretch used in the training view: 1W66, 184–191 */
      const wanted = X.wanted;
      X.wanted = null;
      if (wanted) await choose(wanted); else await choose("1W66", 184);
    } catch (error) {
      X.loaded = false;
      say("Could not load: " + error.message);
    }
  }

  async function choose(entry, residue) {
    const protein = await getJSON("/api/protein?entry=" + encodeURIComponent(entry));
    X.protein = protein;
    X.result = null;
    /* residue numbers in the file can differ from array positions: convert here */
    const wanted = residue === undefined ? -1 : protein.seq_ids.indexOf(residue);
    X.start = clampStart(wanted >= 0 ? wanted : Math.floor(size() / 3));
    centreWindow();
    $("#xProtein").value = entry;
    $("#xAbout").textContent = `${protein.residues} residues · ${num(protein.resolution)} Å X-ray · ${protein.families[0] || "no family found"}`;
    const warnings = [];
    if (protein.split === "train") warnings.push("The model learned from this protein, so errors here look better than they should.");
    if (protein.split === "validation") warnings.push("Validation protein: not used to learn the weights, but used to choose which saved version to keep.");
    if (protein.flags.includes("shared fold")) warnings.push("Its overall 3D shape is similar to a training protein.");
    if (protein.flags.includes("possible multimer")) warnings.push("It may work with partner chains that the model cannot see.");
    if (protein.flags.includes("lab tag residues")) warnings.push("It contains short laboratory tag residues.");
    $("#xWarnings").innerHTML = warnings.map(w => `<p class="warning">${esc(w)}</p>`).join("");
    await run(true);
  }

  async function run(orient) {
    const token = ++X.token, entry = X.protein.entry;
    $("#xRange").textContent = `Hidden ${residues(X.start, X.start + X.length - 1)}`;
    $("#xLength").value = X.length;
    renderTracks();
    say("Computing on the processor… (the first run takes a few seconds)");
    try {
      const result = await getJSON(`/api/predict?entry=${encodeURIComponent(entry)}&start=${X.start}&length=${X.length}&seed=${X.seed}`);
      if (token !== X.token) return;                    /* a newer request replaced this one */
      X.result = result;
      /* neighbours of each residue in the true structure: within 8 Å, 3+ steps away */
      X.contacts = result.truth.map((p, i) => result.truth.reduce((n, q, j) => n + (Math.abs(i - j) >= 3 && dist(p, q) < 8), 0));
      viewer.show(result, orient);
      renderScores();
      renderTracks();
      say(`PDB ${entry} · residues ${residues(X.start, X.start + X.length - 1)} hidden · model seed ${result.seed}, saved step ${int(result.step)}`);
    } catch (error) {
      if (token === X.token) say("Could not compute: " + error.message);
    }
  }

  function renderScores() {
    const s = X.result.scores, n = X.result.length;
    const order = [["model", "Graph model", "● ", "--model-text"], ["straight line", "Straight line", "╌ ", "--line-text"], ["geometry repair", "Geometry repair", "··· ", "--repair-text"], ["truth", "True structure", "● ", "--truth-text"]];
    const lowest = Math.min(s.model.rmsd, s["straight line"].rmsd, s["geometry repair"].rmsd);
    $("#xScores").innerHTML = `<thead><tr><th>This region</th><th>Error Å</th><th>Spacing Å</th><th>Squash</th><th>Bumps</th></tr></thead><tbody>` +
      order.map(([key, name, mark, color]) => `<tr><td><span style="color:var(${color})">${mark}</span>${name}</td><td class="${key !== "truth" && s[key].rmsd === lowest ? "lowest" : ""}">${key === "truth" ? "–" : num(s[key].rmsd)}</td><td>${num(s[key].spacing)}</td><td>${s[key].squashed}/${n}</td><td>${s[key].bumps}/${n}</td></tr>`).join("") + "</tbody>";
  }

  function renderValidation(summary) {
    const m = summary.methods;
    $("#xValidation").innerHTML = `<thead><tr><th>${summary.validation_proteins.length} validation proteins</th><th>Model</th><th>Line</th><th>Repair</th></tr></thead><tbody>` +
      LENGTHS.map(n => `<tr><td>${n} hidden</td><td class="lowest">${num(m.model[n].rmsd)}</td><td>${num(m["straight line"][n].rmsd)}</td><td>${num(m["geometry repair"][n].rmsd)}</td></tr>`).join("") + "</tbody>";
    $("#xNote").textContent = `Error is RMSD in Å, lower is better. Validation values are means over ${summary.seeds.length} seeds. Spacing is the distance from 3.8 Å per chain step. Squash: too close to a residue two steps away. Bumps: too close to another part of the chain.`;
  }

  /* ---------- tracks ---------- */
  function renderTracks() {
    const p = X.protein, W = svg.clientWidth;
    if (!p || !W) return;
    const L = W < 700 ? 92 : 132, count = span(), cw = (W - L - 6) / count, from = X.from, to = from + count;
    const H = 322, rows = [22, 76, 130, 184, 238, 300];
    const x = i => L + (i - from) * cw, mid = i => x(i) + cw / 2;
    X.geometry = { L, cw };
    const visible = Array.from({ length: count }, (_, k) => from + k);
    const r = current();
    let out = "";
    const band = (a, b, cls) => { const left = Math.max(x(a), L), right = Math.min(x(b + 1), x(to)); return right > left ? `<rect class="${cls}" x="${left}" y="${rows[0]}" width="${right - left}" height="${rows[5] - rows[0] + 4}"/>` : ""; };
    out += band(X.start, X.start + X.length - 1, "band");
    if (X.drag && !X.drag.move && X.drag.current !== X.drag.anchor) out += band(Math.min(X.drag.anchor, X.drag.current), Math.max(X.drag.anchor, X.drag.current), "choosing");
    out += `<path class="rule" d="${rows.map(y => `M${L} ${y}H${x(to)}`).join("")}"/>`;
    const label = (y, name, note) => `<text class="name" x="0" y="${y}">${name}</text>${note ? `<text class="sub" x="0" y="${y + 14}">${note}</text>` : ""}`;

    /* position and sequence */
    out += label(15, "Position") + label(41, "Sequence");
    const every = cw > 14 ? 10 : 20;
    for (const i of visible) if (p.seq_ids[i] % every === 0) out += `<text class="mono" x="${mid(i)}" y="15" text-anchor="middle">${p.seq_ids[i]}</text>`;
    if (cw >= 8.5) for (const i of visible) out += `<text class="mono letter${i >= X.start && i < X.start + X.length ? " on" : ""}" x="${mid(i)}" y="41" text-anchor="middle">${p.sequence[i]}</text>`;
    else out += `<text class="sub" x="${L + 6}" y="41">zoom in to read the letters</text>`;

    /* helices and strands */
    out += label(66, "Helix / strand") + `<path class="loop" d="M${L} 62H${x(to)}"/>`;
    for (let i = from; i < to;) {
      const kind = p.structure[i];
      let j = i;
      while (j + 1 < to && p.structure[j + 1] === kind) j++;
      const a = x(i), b = x(j + 1), head = Math.min(10, (b - a) / 2);
      if (kind === "H") out += `<rect class="helix" x="${a}" y="54" width="${b - a}" height="16" rx="8"/>`;
      if (kind === "E") out += `<polygon class="strand" points="${a},58 ${b - head},58 ${b - head},53 ${b},62 ${b - head},71 ${b - head},66 ${a},66"/>`;
      i = j + 1;
    }

    /* error of each hidden residue, one row per method */
    const errors = r && [["Error · model", "model", r.prediction, "model"], ["Error · line", "line", r.line, "straight line"], ["Error · repair", "repair", r.repair, "geometry repair"]]
      .map(([name, cls, points, key]) => ({ name, cls, key, values: r.hidden.map((i, k) => dist(points[k], r.truth[i])) }));
    const top = errors ? Math.max(8, Math.ceil(Math.max(...errors.flatMap(e => e.values)))) : 8;
    ["model", "line", "repair"].forEach((cls, row) => {
      const base = rows[2 + row] - 2;
      out += label(base - 18, ["Error · model", "Error · line", "Error · repair"][row], `0–${top} Å`);
      if (!errors) return;
      errors[row].values.forEach((v, k) => {
        const i = r.hidden[k], h = v / top * 44;
        if (i >= from && i < to) out += `<rect class="bar-${cls}" x="${x(i) + cw * .2}" y="${base - h}" width="${cw * .6}" height="${h}"/>`;
      });
      const right = x(X.start + X.length) + 8, text = `RMSD ${num(r.scores[errors[row].key].rmsd)} Å`;
      if (right + 90 < W) out += `<text class="mono" x="${Math.max(right, L + 8)}" y="${base - 4}">${text}</text>`;
      else out += `<text class="mono" x="${x(X.start) - 8}" y="${base - 4}" text-anchor="end">${text}</text>`;
    });

    /* crowding of the true structure */
    out += label(278, "Contacts (true)", "within 8 Å");
    if (r && X.contacts) {
      const most = Math.max(1, ...X.contacts);
      out += `<path class="contacts" d="M${L} ${rows[5]}${visible.map(i => `V${rows[5] - X.contacts[i] / most * 44}H${x(i + 1)}`).join("")}V${rows[5]}Z"/>`;
    }
    const centre = Math.max(L + 60, Math.min(x(X.start + X.length / 2), W - 60));
    out += `<text class="bandlabel" x="${centre}" y="${H - 5}" text-anchor="middle">hidden ${residues(X.start, X.start + X.length - 1)}</text>`;
    svg.setAttribute("viewBox", `0 0 ${W} ${H}`);
    svg.innerHTML = out;
    $("#xWindow").textContent = residues(from, to - 1);
  }

  const indexAt = e => {
    const px = e.clientX - svg.getBoundingClientRect().left, { L, cw } = X.geometry;
    return px < L ? null : Math.max(X.from, Math.min(X.from + span() - 1, X.from + Math.floor((px - L) / cw)));
  };
  svg.addEventListener("pointerdown", e => {
    if (!X.protein) return;
    const i = indexAt(e);
    if (i === null) return;
    e.preventDefault(); hideTip(); svg.setPointerCapture(e.pointerId);
    X.drag = { anchor: i, current: i, move: i >= X.start && i < X.start + X.length, origin: X.start };
  });
  svg.addEventListener("pointermove", e => {
    if (!X.protein) return;
    const i = indexAt(e);
    if (X.drag) {
      if (i === null || i === X.drag.current) return;
      X.drag.current = i;
      if (X.drag.move) X.start = clampStart(X.drag.origin + i - X.drag.anchor);
      renderTracks();
      return;
    }
    if (i === null) { hideTip(); return; }
    const p = X.protein, r = current(), k = r ? r.hidden.indexOf(i) : -1;
    const kind = { H: "helix", E: "strand" }[p.structure[i]] || "other";
    showTip(e, `<b>${p.sequence[i]}${p.seq_ids[i]}</b> ${kind}` + (r ? `<div>contacts<span>${X.contacts[i]}</span></div>` : "") +
      (k >= 0 ? tipRow(css("--model"), "model", num(dist(r.prediction[k], r.truth[i])) + " Å") + tipRow(css("--line"), "line", num(dist(r.line[k], r.truth[i])) + " Å") + tipRow(css("--repair"), "repair", num(dist(r.repair[k], r.truth[i])) + " Å") : ""));
  });
  svg.addEventListener("pointerup", () => {
    const d = X.drag;
    if (!d) return;
    X.drag = null;
    if (d.move) { if (X.start !== d.origin) run(true); else renderTracks(); return; }
    const low = Math.min(d.anchor, d.current), high = Math.max(d.anchor, d.current);
    if (high - low >= 2) { X.length = Math.max(4, Math.min(12, high - low + 1)); X.start = clampStart(low); }
    else X.start = clampStart(d.anchor);
    run(true);
  });
  svg.addEventListener("pointercancel", () => { X.drag = null; renderTracks(); });
  svg.addEventListener("pointerleave", hideTip);
  let keyTimer;
  svg.addEventListener("keydown", e => {
    const move = { ArrowLeft: -1, ArrowRight: 1 }[e.key];
    if (!move || !X.protein) return;
    e.preventDefault();
    X.start = clampStart(X.start + move);
    if (X.start < X.from || X.start + X.length > X.from + span()) centreWindow();
    renderTracks();
    clearTimeout(keyTimer);
    keyTimer = setTimeout(() => run(true), 250);
  });

  /* ---------- controls ---------- */
  const pan = direction => { X.from = clampFrom(X.from + direction * Math.ceil(span() / 3)); renderTracks(); };
  const zoom = step => { X.zoom = Math.max(0, Math.min(SPANS.length - 1, X.zoom + step)); centreWindow(); renderTracks(); };
  $("#xPanLeft").onclick = () => X.protein && pan(-1);
  $("#xPanRight").onclick = () => X.protein && pan(1);
  $("#xZoomIn").onclick = () => X.protein && zoom(-1);
  $("#xZoomOut").onclick = () => X.protein && zoom(1);
  $("#xProtein").onchange = e => choose(e.target.value).catch(error => say(error.message));
  $("#xLength").onchange = e => { X.length = +e.target.value; X.start = clampStart(X.start); run(true); };
  $("#xSeed").onchange = e => { X.seed = +e.target.value; run(false); };
  $("#xView").onchange = e => viewer.setMode(e.target.value);
  for (const id of ["xTruth", "xModel", "xLine", "xRepair"]) $("#" + id).onchange = () => viewer.draw();

  TABS.explorer = {
    show() {
      if (!X.loaded) { load(); return; }
      const wanted = X.wanted;
      X.wanted = null;
      if (wanted && wanted !== X.protein?.entry) choose(wanted).catch(error => say(error.message));
      else { viewer.draw(); renderTracks(); }
    },
    resize() { viewer.draw(); renderTracks(); },
  };
  return {
    /* used by the Data tab: open a protein here */
    open(entry) { X.wanted = entry; location.hash = "explorer"; },
  };
})();
