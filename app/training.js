"use strict";
/* Training tab: reads /api/run every few seconds while visible. Changes nothing. */
(() => {
  const state = { runs: [], id: null, data: null, keys: {}, gap: 1, active: false, loop: 0 };
  const shown = () => ({ truth: $("#showTruth").checked, model: $("#showModel").checked, line: $("#showLine").checked });
  const viewer = MolViewer($("#mol"), region => hiddenTraces(region, shown()));
  const currentGap = () => state.data?.preview?.gaps?.[state.gap];

  function setLamp(kind, text) { $("#lamp").dataset.state = kind; $("#lamp b").textContent = text; }

  function renderStatus(d) {
    const s = d.status || {}, c = d.config.settings, age = s.heartbeat ? d.now - s.heartbeat : null;
    const phase = s.phase || "starting";
    if (phase === "finished") setLamp("complete", "COMPLETE");
    else if (phase === "failed") setLamp("failed", "FAILED");
    else if (phase === "paused") setLamp("paused", "PAUSED");
    else if (age != null && age > 60) setLamp("stalled", "STALLED");
    else setLamp("running", phase === "evaluating" ? "EVALUATING" : phase === "training" ? "TRAINING" : "STARTING");
    const done = (s.step || 0) / (s.total_steps || c.steps);
    $("#fill").style.width = (100 * done).toFixed(1) + "%";
    const running = phase === "training" || phase === "evaluating";
    $("#progressText").textContent = `step ${int(s.step)} / ${int(s.total_steps || c.steps)}` + (running && s.eta_s != null ? ` · about ${duration(s.eta_s)} left` : "");
    $("#runInfo").innerHTML = rows([
      ["Run", d.config.run], ["Started", d.config.started.replace("T", " ")], ["Elapsed", duration(s.elapsed_s)],
      ["Step", `${int(s.step)} of ${int(c.steps)}`], ["Speed", s.steps_per_s ? num(s.steps_per_s, 1) + " steps/s" : "–"],
      ["Best step", int(s.best_step)], ["Best score", num(s.best_score, 3) + " Å"], ["Device", d.config.device],
      ["Last signal", phase === "finished" ? "run ended" : age == null ? "–" : duration(age) + " ago"],
      ...(s.message ? [["Message", s.message]] : [])]);
  }

  function renderMethod(d) {
    const c = d.config, s = c.settings;
    $("#method").innerHTML = rows([
      ["Model", `equivariant GNN (EGNN style), ${s.layers} layers × ${s.width}`], ["Parameters", int(c.parameters)],
      ["Start", "straight line; only hidden residues move"], ["Edges", `chain neighbours and pairs under ${s.contact_cutoff} Å`],
      ["Hidden", `${s.min_gap}–${s.max_gap} residues, drawn at random`], ["Batch", `${s.batch} regions per step`],
      ["Optimiser", `Adam, ${s.lr} to ${s.lr_final} (cosine)`], ["Loss", `position MSE + ${s.spacing_weight} × spacing`],
      ["Training", `${c.train_proteins} proteins`], ["Validation", `${c.validation_proteins} proteins, ${c.validation_gaps} fixed regions`],
      ["Selection", "lowest mean RMSD over 4, 8 and 12"], ["Seed", s.seed], ["Test set", "not loaded"]]);
  }

  function renderTables(d) {
    const best = d.metrics.filter(r => r.best).pop(), n = d.config.validation_proteins;
    if (best) {
      $("#bestStep").textContent = `step ${int(best.step)}${best.step === 0 ? " (untrained, equals the straight line)" : ""}`;
      const row = (name, model, line, sm, sl, better, cls = "") => `<tr class="${cls}"><td>${name}</td><td>${num(model)}</td><td>${num(line)}</td><td>${delta(model, line)}</td><td>${num(sm)}</td><td>${num(sl)}</td><td>${better} of ${n}</td></tr>`;
      const mean = key => LENGTHS.reduce((t, k) => t + best[key][k], 0) / 3;
      $("#result").innerHTML = `<thead><tr><th>Hidden</th><th>Model Å</th><th>Line Å</th><th>Change</th><th>Spacing err. model</th><th>Spacing err. line</th><th>Proteins better</th></tr></thead><tbody>` +
        LENGTHS.map(k => row(k + " residues", best.val[k], best.line[k], best.spacing[k], best.line_spacing[k], best.better_by_length[k])).join("") +
        row("mean", best.score, best.line_score, mean("spacing"), mean("line_spacing"), best.better, "total") + "</tbody>";
    }
    const values = d.values?.proteins || {};
    $("#samples").innerHTML = `<thead><tr><th>PDB</th><th>Residues</th><th>Res. Å</th><th>4 hidden</th><th>8 hidden</th><th>12 hidden</th><th class="left">Quality flags</th></tr></thead><tbody>` +
      d.config.samples.map(p => `<tr><td>${esc(p.entry)}</td><td>${p.residues}</td><td>${num(p.resolution)}</td>` +
        LENGTHS.map(k => { const v = values[p.entry]?.[k]; return `<td>${v ? num(v.rmsd) + " " + delta(v.rmsd, v.line) : "–"}</td>`; }).join("") +
        `<td class="left">${flagTags(p.flags)}</td></tr>`).join("") + "</tbody>";
  }

  function renderCharts(d) {
    const m = d.metrics, steps = m.map(r => r.step), xMax = d.config.settings.steps;
    let best = -1; m.forEach((r, i) => { if (r.best) best = i; });
    for (const k of LENGTHS) lineChart($("#val" + k), { steps, xMax, best, series: [
      { name: "model", color: css("--model"), values: m.map(r => r.val[k]) },
      { name: "straight line", color: css("--line"), dash: true, values: m.map(r => r.line[k]) }] });
    const trained = m.filter(r => r.train_loss != null);
    lineChart($("#loss"), { steps: trained.map(r => r.step), xMax, series: [{ name: "loss", color: css("--ink2"), values: trained.map(r => r.train_loss) }] });
  }

  function renderStructure(orient) {
    const gaps = state.data?.preview?.gaps;
    if (!gaps) { viewer.show(null); return; }
    $("#gapTabs").innerHTML = gaps.map((g, i) => `<button type="button" data-gap="${i}" class="${i === state.gap ? "on" : ""}">${g.length} hidden · ${esc(g.entry)}</button>`).join("");
    const gap = currentGap(), first = gap.hidden[0], last = gap.hidden[gap.hidden.length - 1];
    $("#readout").textContent = `PDB ${gap.entry}   residues ${gap.seq_ids[first]}–${gap.seq_ids[last]} hidden   checkpoint step ${int(state.data.preview.step)}\nRMSD  model ${num(gap.rmsd)} Å   straight line ${num(gap.line_rmsd)} Å`;
    renderSequence($("#sequence"), gap, new Set(gap.hidden));
    barChart($("#residues"), gap.hidden.map(i => [gap.sequence[i], gap.seq_ids[i]]), [
      { name: "model", color: css("--model"), values: gap.hidden.map((i, k) => dist(gap.prediction[k], gap.truth[i])) },
      { name: "straight line", color: css("--line"), values: gap.hidden.map((i, k) => dist(gap.line[k], gap.truth[i])) }]);
    viewer.show(gap, orient);
  }

  function render(d) {
    state.data = d;
    if (!d.config) return;
    renderStatus(d);
    const keys = { method: d.id, metrics: d.id + d.metrics.length + "/" + (d.metrics.at(-1)?.step), preview: d.id + (d.preview?.step ?? "") };
    if (keys.method !== state.keys.method) renderMethod(d);
    if (keys.metrics !== state.keys.metrics) { renderCharts(d); renderTables(d); }
    if (keys.preview !== state.keys.preview) renderStructure(state.keys.method !== keys.method || !state.keys.shown);
    keys.shown = Boolean(d.preview);
    state.keys = keys;
    const log = $("#log"), atEnd = log.scrollTop + log.clientHeight >= log.scrollHeight - 8, text = d.log.join("\n");
    if (log.textContent !== text) { log.textContent = text; if (atEnd) log.scrollTop = log.scrollHeight; }
    $("#updated").textContent = "Updated " + new Date().toLocaleTimeString("en-GB");
  }

  async function refresh() {
    try {
      const runs = await getJSON("/api/runs");
      if (runs.join() !== state.runs.join()) {
        /* follow a run that has just started; otherwise keep the selected one */
        const added = runs.filter(r => !state.runs.includes(r));
        if (state.runs.length && added.length) state.id = added.at(-1);
        else if (!runs.includes(state.id)) state.id = runs.at(-1) || null;
        state.runs = runs;
        $("#runSelect").innerHTML = runs.map(r => `<option${r === state.id ? " selected" : ""}>${esc(r)}</option>`).join("");
      }
      if (state.id) render(await getJSON("/api/run?id=" + encodeURIComponent(state.id)));
      else setLamp("none", "NO RUN YET");
    } catch (error) {
      setLamp("failed", "NO CONNECTION");
      console.error(error);
    }
  }

  async function poll(loop) {
    if (!state.active || loop !== state.loop) return;
    await refresh();
    setTimeout(() => poll(loop), 3000);
  }

  $("#gapTabs").onclick = e => { const b = e.target.closest("button"); if (!b) return; state.gap = +b.dataset.gap; renderStructure(true); };
  $("#viewTabs").onclick = e => { const b = e.target.closest("button"); if (!b) return; [...$("#viewTabs").children].forEach(c => c.classList.toggle("on", c === b)); viewer.setMode(b.dataset.view); };
  for (const id of ["showTruth", "showModel", "showLine"]) $("#" + id).onchange = () => viewer.draw();
  $("#runSelect").onchange = e => { state.id = e.target.value; state.keys = {}; refresh(); };

  TABS.training = {
    show() { state.active = true; state.keys = {}; poll(++state.loop); },
    hide() { state.active = false; },
    resize() { if (state.data?.config) { renderCharts(state.data); renderStructure(false); } },
  };

  function delta(model, line) {
    const d = model - line;
    if (Math.abs(d) < .005) return '<span class="delta">= 0.00</span>';
    return d < 0 ? `<span class="delta good">▼ ${num(-d)}</span>` : `<span class="delta bad">▲ ${num(d)}</span>`;
  }
})();
