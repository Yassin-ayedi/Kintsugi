"use strict";
/* Overview, Data, Results and Database tabs. Every number comes from the server,
   which reads it from the project's files; the Database tab can also read Neo4j. */
(() => {
  const cache = {};
  const fetchOnce = url => cache[url] ??= getJSON(url).catch(e => { delete cache[url]; throw e; });
  const page = name => $("#view-" + name);
  const panel = (title, body, cls = "", unit = "") =>
    `<section class="panel ${cls}"><h2>${title}${unit ? ` <span class="unit">${unit}</span>` : ""}</h2>${body}</section>`;
  const failed = (name, error) => { page(name).innerHTML = `<div class="sheet">${panel("Not available", `<div class="body">${esc(error.message)}</div>`)}</div>`; };
  const loading = name => { if (!page(name).innerHTML) page(name).innerHTML = `<div class="sheet">${panel("Loading", '<div class="body">Reading the project files…</div>')}</div>`; };
  const percent = (part, whole) => num(100 * part / whole, 1) + " %";
  const BASELINES = ["straight line", "geometry repair"];
  const METHODS = [["straight line", "Straight line", "--line"], ["geometry repair", "Geometry repair", "--repair"], ["model", "Graph model", "--model"]];
  const legend = () => `<div class="legend">${METHODS.map(([, name, color]) => `<span><i class="swatch" style="background:var(${color})"></i>${name}</span>`).join("")}</div>`;
  function errorChart(box, summary) {
    barChart(box, LENGTHS.map(n => [n, "residues"]), METHODS.map(([key, name, color]) =>
      ({ name, color: css(color), values: LENGTHS.map(n => summary.methods[key][n].rmsd) })), { barMax: 42, values: true });
  }
  /* mean share of hidden residues across seeds, from checks.json */
  function contactShare(checks, source, kind) {
    const list = Object.values(checks);
    return list.reduce((t, c) => t + c.contacts[source][kind] / c.hidden_residues, 0) / list.length * 100;
  }

  /* ---------- overview ---------- */
  async function overview() {
    loading("overview");
    try {
      const [o, r] = await Promise.all([fetchOnce("/api/overview"), fetchOnce("/api/results")]);
      const s = r.summary, n = s.validation_proteins.length, split = o.split;
      const steps = [
        ["Download", o.downloaded, "structures from the Protein Data Bank"],
        ["Filter", o.kept, "clean, complete chains kept"],
        ["Split", `${split.train}/${split.validation}/${split.test}`, "train, validation, test, by family"],
        ["Baselines", BASELINES.length, "straight line and geometry repair"],
        ["Train", `${o.seeds}×${int(o.steps / 1000)}k`, `runs of a ${int(o.parameters)}-parameter graph network`],
        ["Evaluate", o.validation_regions, `hidden regions in ${n} validation proteins`]];
      const better = Math.min(...Object.values(s.better_than_line));
      page("overview").innerHTML = `<div class="sheet">` +
        panel("The question", `<div class="body"><p class="question">Can a graph neural network rebuild a missing stretch of a protein's 3D structure?</p><p>We hide the positions of 4 to 12 residues, keep their amino-acid letters and the rest of the shape, and ask for the missing positions. One point per residue (Cα). This is a focused task, not whole-structure prediction as done by AlphaFold.</p></div>`) +
        panel("From files to results", `<div class="pipeline">${steps.map(([a, b, c]) => `<div class="step"><b>${a}</b><strong>${b}</strong><span>${c}</span></div>`).join("")}</div>`) +
        panel("Position error on validation proteins", `${legend()}<div class="chart tall" id="oChart"></div><p class="note">Average distance of hidden residues from their true places, in Å. Lower is better. Model: mean of ${s.seeds.length} runs.</p>`, "wide7", "preliminary") +
        panel("What it means", `<div class="body"><ul>
          <li>The model has a lower error than both simple methods at every length, and beats the straight line on <b>${better} of ${n}</b> proteins in every run.</li>
          <li>Its chains are <b>not yet realistic</b>: ${num(contactShare(r.checks, "model", "2 apart"), 1)} % of hidden residues are squashed against a residue two steps along (real structures: ${num(contactShare(r.checks, "truth", "2 apart"), 1)} %), and ${num(contactShare(r.checks, "model", "3+ & known"), 1)} % bump into the known chain (real: ${num(contactShare(r.checks, "truth", "3+ & known"), 1)} %).</li>
          <li>Only <b>${n} validation proteins</b>, which also chose the saved versions.</li>
          <li>The straight line is an easy target. Established loop-building tools were not compared.</li>
          <li>The <b>test set is unopened</b>.</li></ul></div>`, "narrow5") +
        panel("Next steps", `<div class="body"><ul><li>Try geometry repair starting from the model's prediction, to fix the chain spacing (not run yet).</li><li>Grow the dataset and check with a learning curve whether more proteins help.</li><li>Compare versions without amino-acid types or without surroundings, to see what the model uses.</li><li>Open the test set once, at the end.</li></ul></div>`) +
        `</div>`;
      errorChart($("#oChart"), s);
    } catch (error) { failed("overview", error); }
  }

  /* ---------- data ---------- */
  const filter = { split: "all", text: "" };
  async function data() {
    loading("data");
    try {
      const { proteins } = await fetchOnce("/api/proteins");
      const count = name => proteins.filter(p => p.split === name).length;
      page("data").innerHTML = `<div class="sheet">` + panel("Proteins", `
        <div class="toolbar"><div class="seg" id="dSplit">${[["all", "All " + proteins.length], ["train", "Training " + count("train")], ["validation", "Validation " + count("validation")], ["test", "Test " + count("test")]].map(([k, label]) => `<button type="button" data-s="${k}" class="${filter.split === k ? "on" : ""}">${label}</button>`).join("")}</div>
        <label class="field">Search <input id="dSearch" type="search" placeholder="code or family" value="${esc(filter.text)}"></label><span class="hint">select a training or validation protein to open it in the Explorer</span></div>
        <div class="scroll"><table class="data pick" id="dTable"></table></div>`, "", "family groups never cross the training, validation and test sets") + `</div>`;
      const draw = () => {
        const text = filter.text.trim().toLowerCase();
        const list = proteins.filter(p => (filter.split === "all" || p.split === filter.split) && (!text || (p.entry + " " + p.families.join(" ")).toLowerCase().includes(text)));
        $("#dTable").innerHTML = `<thead><tr><th>PDB</th><th>Residues</th><th>Res. Å</th><th class="left">Set</th><th>Group</th><th class="left">Families</th><th class="left">Quality flags</th></tr></thead><tbody>` +
          list.map(p => `<tr data-entry="${esc(p.entry)}" tabindex="${p.split === "test" ? -1 : 0}" class="${p.split === "test" ? "locked" : ""}"><td>${esc(p.entry)}</td><td>${p.residues}</td><td>${num(p.resolution)}</td><td class="left">${p.split === "test" ? "test · locked" : SPLIT_NAMES[p.split]}</td><td>${p.group}</td><td class="wrap">${esc(p.families.slice(0, 3).join("; ") || "none found")}</td><td class="left">${flagTags(p.flags)}</td></tr>`).join("") + "</tbody>";
      };
      draw();
      $("#dSplit").onclick = e => { const b = e.target.closest("button"); if (!b) return; filter.split = b.dataset.s; [...$("#dSplit").children].forEach(c => c.classList.toggle("on", c === b)); draw(); };
      $("#dSearch").oninput = e => { filter.text = e.target.value; draw(); };
      const open = row => { if (row && !row.classList.contains("locked")) explorer.open(row.dataset.entry); };
      $("#dTable").onclick = e => open(e.target.closest("tr[data-entry]"));
      $("#dTable").onkeydown = e => { if (e.key === "Enter") open(e.target.closest("tr[data-entry]")); };
    } catch (error) { failed("data", error); }
  }

  /* ---------- results ---------- */
  async function results() {
    loading("results");
    try {
      const r = await fetchOnce("/api/results"), s = r.summary, runs = Object.keys(r.checks);
      const m = s.methods;
      const cell = (key, n, field) => num(m[key][n][field]) + (key === "model" && m.model[n][field + "_sd"] != null ? ` <span class="delta">± ${num(m.model[n][field + "_sd"])}</span>` : "");
      const lowest = (key, n) => METHODS.every(([other]) => m[key][n].rmsd <= m[other][n].rmsd) ? "lowest" : "";
      const main = `<div class="scroll"><table class="data"><thead><tr><th></th>${LENGTHS.map(n => `<th>Error, ${n} hidden</th>`).join("")}${LENGTHS.map(n => `<th>Spacing, ${n} hidden</th>`).join("")}</tr></thead><tbody>` +
        METHODS.map(([key, name]) => `<tr><td>${name}</td>${LENGTHS.map(n => `<td class="${lowest(key, n)}">${cell(key, n, "rmsd")}</td>`).join("")}${LENGTHS.map(n => `<td>${cell(key, n, "spacing")}</td>`).join("")}</tr>`).join("") +
        `</tbody></table></div><p class="note">All values in Å, lower is better. ± is the standard deviation across ${s.seeds.length} training runs. Mean of per-protein means over ${s.regions} fixed hidden regions.</p>`;
      const contacts = `<div class="scroll"><table class="data"><thead><tr><th></th><th>Squashed</th><th>Bumps</th><th>Any close contact</th></tr></thead><tbody>` +
        [["truth", "Real structures"], ["straight line", "Straight line"], ["model", "Graph model"]].map(([key, name]) => `<tr><td>${name}</td>${["2 apart", "3+ & known", "any"].map(k => `<td>${num(contactShare(r.checks, key, k), 1)} %</td>`).join("")}</tr>`).join("") +
        `</tbody></table></div><p class="note">Share of hidden residues closer than 4 Å to another residue. Squashed: two steps along the chain. Bumps: a known residue three or more steps away. Model: mean of the runs.</p>`;
      const proteins = `<div class="scroll"><table class="data"><thead><tr><th rowspan="2">PDB</th>${LENGTHS.map(n => `<th colspan="3">${n} hidden: error Å</th>`).join("")}<th rowspan="2" class="left">Quality flags</th></tr><tr>${LENGTHS.map(() => "<th>Line</th><th>Repair</th><th>Model</th>").join("")}</tr></thead><tbody>` +
        s.validation_proteins.map(e => { const p = s.proteins[e]; return `<tr><td>${esc(e)}</td>${LENGTHS.map(n => { const v = p[n], low = Math.min(v.line, v.repair, v.model); return [v.line, v.repair, v.model].map(x => `<td class="${x === low ? "lowest" : ""}">${num(x)}</td>`).join(""); }).join("")}<td class="left">${flagTags(p.flags)}</td></tr>`; }).join("") + "</tbody></table></div>";
      const names = Object.keys(r.checks[runs[0]].checks);
      const safety = `<div class="scroll"><table class="data"><thead><tr><th>Re-test on the saved model</th>${runs.map(x => `<th>${esc(x.replace("egnn-v1_", ""))}</th>`).join("")}</tr></thead><tbody>` +
        names.map(k => `<tr><td>${esc(k)}</td>${runs.map(x => { const [ok, v] = r.checks[x].checks[k]; return `<td><span class="${ok ? "pass" : "fail"}">${ok ? "✓ PASS" : "✕ FAIL"}</span> <span class="delta">${v === 0 ? "0" : v.toExponential(0)}</span></td>`; }).join("")}</tr>`).join("") +
        `</tbody></table></div><p class="note">The number is the largest difference found, in Å. Scrambling the true hidden positions must change nothing: that is the leakage test.</p>`;
      const selection = `<div class="scroll"><table class="data"><thead><tr><th>Run</th><th>Saved step</th><th>Saved score</th><th>Last step score</th><th>Difference</th></tr></thead><tbody>` +
        s.selection.map(x => `<tr><td>seed ${x.seed}</td><td>${int(x.best_step)}</td><td>${num(x.best_score, 3)}</td><td>${num(x.final_score, 3)}</td><td>${num(x.final_score - x.best_score, 3)}</td></tr>`).join("") +
        `</tbody></table></div><p class="note">Score: mean error over the three lengths, Å. Keeping the best version on validation barely changed it.</p>`;
      page("results").innerHTML = `<div class="sheet">` +
        panel("Position error and chain spacing", main, "", "validation proteins only, preliminary") +
        panel("Error by method", `${legend()}<div class="chart tall" id="rChart"></div>`, "wide7", "Å") +
        panel("Chain realism", contacts, "narrow5") +
        panel("Each validation protein", proteins, "", "model: mean of the runs") +
        panel("Safety checks", safety, "half") + panel("Choosing the saved version", selection, "half") + `</div>`;
      errorChart($("#rChart"), s);
    } catch (error) { failed("results", error); }
  }

  /* ---------- database ---------- */
  const QUERIES = [
    ["Count what is stored", "One row per node type.", "MATCH (n)\nRETURN labels(n)[0] AS type, count(*) AS total\nORDER BY total DESC"],
    ["One protein as a graph", "Residues of 1TVQ with chain and contact links. Use the graph view.", "MATCH (a:Residue)-[link:NEXT|CONTACT]->(b:Residue)\nWHERE a.key STARTS WITH '1TVQ:'\nRETURN a, link, b"],
    ["The largest family group", "Why seven proteins must stay on the same side of the split.", "MATCH (a:Protein {group: 0})-[link:IN_FAMILY]->(f:Family)\nRETURN a, link, f"],
    ["Leakage check", "A family with members in two different sets. The expected answer is no rows.", "MATCH (a:Protein)-[:IN_FAMILY]->(f:Family)<-[:IN_FAMILY]-(b:Protein)\nWHERE a.split <> b.split\nRETURN f.name, a.entry, b.entry"],
    ["Compare methods on validation proteins", "The graph model appears after its scores are loaded.", "MATCH (run:Run)-[s:SCORED]->(g:Gap)\nMATCH (p:Protein {entry: g.entry})\nWHERE p.split = 'validation'\nRETURN g.length AS hidden, run.method AS method,\n       round(avg(s.rmsd), 2) AS mean_error\nORDER BY hidden, method"],
    ["Where does the model fail?", "Hardest regions with the number of known residues around them. Needs the model scores.", "MATCH (:Run {method: 'egnn-v1 seed 0'})-[s:SCORED]->(g:Gap)\nMATCH (g)-[:HIDES]->(h)\nOPTIONAL MATCH (h)-[c:CONTACT]-(n)\nWHERE c.seq_sep >= 5 AND NOT (g)-[:HIDES]->(n)\nRETURN g.key AS region, round(s.rmsd, 2) AS error,\n       count(DISTINCT n) AS known_neighbours\nORDER BY error DESC LIMIT 10"]];

  function schema() {
    const box = (x, y, name, props) => `<rect x="${x}" y="${y}" width="190" height="${34 + props.length * 15}" rx="2"/><text class="label" x="${x + 10}" y="${y + 21}">${name}</text>${props.map((p, i) => `<text class="prop" x="${x + 10}" y="${y + 38 + i * 15}">${p}</text>`).join("")}`;
    const arrow = (d, label, x, y, anchor = "middle") => `<path d="${d}" marker-end="url(#head)"/><text class="rel" x="${x}" y="${y}" text-anchor="${anchor}">${label}</text>`;
    return `<svg class="schema" viewBox="0 0 900 330" role="img" aria-label="Graph model: proteins link to families and residues; residues link to each other; gaps hide residues; runs score gaps">
      <defs><marker id="head" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="8" markerHeight="8" orient="auto"><path d="M0 0L10 5L0 10" /></marker></defs>
      ${box(20, 20, "Family", ["key, source, name"])}
      ${box(20, 135, "Protein", ["entry, resolution", "length, split, group"])}
      ${box(500, 135, "Residue", ["key, index, seq_id", "aa, x, y, z"])}
      ${box(330, 255, "Gap", ["key, length, start_index"])}
      ${box(20, 255, "Run", ["method"])}
      ${arrow("M115 135V71", "IN_FAMILY", 124, 107, "start")}
      ${arrow("M210 167H498", "HAS_RESIDUE", 354, 159)}
      ${arrow("M545 135C520 70 610 70 590 133", "NEXT", 567, 76)}
      ${arrow("M690 150C790 105 800 235 692 188", "CONTACT {distance, seq_sep}", 700, 118, "start")}
      ${arrow("M520 275C570 270 595 235 595 201", "HIDES", 590, 262, "start")}
      ${arrow("M210 280H328", "SCORED {rmsd}", 269, 272)}
    </svg>`;
  }

  /* live panels: read from Neo4j when the interface was started with --neo4j */
  const STATES = { match: ["pass", "✓"], "with model": ["pass", "✓ with model"], differs: ["fail", "✕ differs"],
    "not loaded": ["muted", "not loaded"], pass: ["pass", "✓ PASS"], fail: ["fail", "✕ FAIL"], "not checked": ["fail", "✕ not checked"] };
  const mark = state => `<span class="${STATES[state][0]}">${STATES[state][1]}</span>`;
  const ran = (text, values = "") => `<details class="ran"><summary>Query that ran</summary>${values ? `<p class="mono">${esc(values)}</p>` : ""}<pre class="cypher">${esc(text)}</pre></details>`;
  const again = '<button type="button" class="small" data-again>Read again</button>';
  const picked = { entry: "1W66", key: "1W66:8:183" };           // the guide's example region

  function expectedPanel(d) {
    const table = (title, items) => `<tr class="group"><th colspan="2">${title}</th></tr>` + Object.entries(items).map(([k, v]) => `<tr><td>${k}</td><td>${int(v)}</td></tr>`).join("");
    return panel("Expected contents", `<table class="data"><tbody>${table("Nodes", d.nodes)}${table("Relationships", d.relationships)}</tbody></table><p class="note">Counted from the project files the way the loaders count them, not read from the database. <span class="mono">load_gnn_results.py</span> adds ${d.model.runs} more runs and ${int(d.model.scored)} SCORED links.</p>`, "narrow5", "from the files");
  }

  function offlinePanel(reason) {
    const how = reason.includes("--neo4j")
      ? 'Start the <b>protein</b> instance in Neo4j Desktop. Stop this interface, run <span class="mono">python src/serve_app.py --neo4j</span> in a terminal, type your password at the hidden prompt, then reload this page.'
      : "Check that the <b>protein</b> instance is started in Neo4j Desktop, then read again.";
    return panel("Live from Neo4j", `<div class="body"><p class="warning">Not connected: ${esc(reason)}</p><p>${how}</p>${again}</div>`, "", "not connected");
  }

  function storedPanel(live) {
    const group = (title, kind) => `<tr class="group"><th colspan="4">${title}</th></tr>` + live.contents.filter(r => r.kind === kind).map(r => `<tr><td>${esc(r.name)}</td><td>${int(r.stored)}</td><td>${int(r.state === "with model" ? r.with_model : r.expected)}</td><td class="left">${mark(r.state)}</td></tr>`).join("");
    const model = live.contents.filter(r => r.with_model);
    const loaded = !model.length ? "" : model.every(r => r.state === "with model") ? "The model's scores are loaded."
      : model.every(r => r.state === "match") ? 'The model\'s scores are not loaded yet: run <span class="mono">python src/load_gnn_results.py</span>.'
      : "Check the Run and SCORED rows.";
    return panel("Contents", `<table class="data"><thead><tr><th></th><th>In Neo4j</th><th>Expected</th><th class="left">Check</th></tr></thead><tbody>${group("Nodes", "nodes")}${group("Relationships", "relationships")}</tbody></table><p class="note">${loaded} Expected numbers are counted from the project files. ${again}</p>`, "narrow5", "live, read at " + esc(live.read_at));
  }

  function regionPanel(live) {
    return panel("Neighbours of a hidden region", `<div class="toolbar"><label class="field">Protein <select id="dbEntry">${live.proteins.map(e => `<option${e === picked.entry ? " selected" : ""}>${esc(e)}</option>`).join("")}</select></label><label class="field">Region <select id="dbKey"></select></label></div><div id="dbRegion"><div class="body">Reading Neo4j…</div></div>`, "wide7", "live, validation proteins");
  }

  function leakPanel(live) {
    const k = live.leak;
    const said = k.state === "not checked" ? "An empty answer proves nothing here: family links or sets are missing in the database."
      : `${int(k.links)} family links checked; ${int(k.without_set)} proteins without a set.`;
    const list = k.found.length ? `<div class="scroll short"><table class="data"><thead><tr><th>Family</th><th>Protein</th><th>Protein</th></tr></thead><tbody>${k.found.slice(0, 50).map(r => `<tr><td>${esc(r.family)}</td><td>${esc(r.first)}</td><td>${esc(r.second)}</td></tr>`).join("")}</tbody></table></div>` : "";
    return panel("Family leak check", `<div class="body"><p class="verdict">${mark(k.state)} · ${int(k.found.length)} rows</p><p>A row would be a family with proteins in two different sets. ${said}</p></div>${list}${ran(live.queries.leaks)}`, "narrow5", "live");
  }

  function comparisonPanel(live) {
    const order = m => BASELINES.includes(m) ? String(BASELINES.indexOf(m)) : "z" + m;
    const methods = [...new Set(live.comparison.map(r => r.method))].sort((a, b) => order(a).localeCompare(order(b)));
    const cell = (method, n) => { const r = live.comparison.find(x => x.method === method && String(x.hidden) === n); return r ? `<td>${num(r.mean_rmsd)} ${mark(r.state)}</td>` : "<td>–</td>"; };
    const regions = live.comparison.find(r => r.regions)?.regions;
    return panel("Method comparison on validation proteins", `<div class="scroll"><table class="data"><thead><tr><th>Method</th>${LENGTHS.map(n => `<th>${n} hidden</th>`).join("")}</tr></thead><tbody>${methods.map(m => `<tr><td>${esc(m)}</td>${LENGTHS.map(n => cell(m, n)).join("")}</tr>`).join("")}</tbody></table></div><p class="note">Mean position error in Å over ${int(regions)} hidden regions per length, read from Neo4j. ✓ means it equals the value computed from the project files.</p>${ran(live.queries.comparison)}`, "", "live");
  }

  async function showRegions(queries) {
    const { entry } = picked;
    try {
      const { regions } = await getJSON("/api/live/regions?entry=" + encodeURIComponent(entry));
      if (entry !== picked.entry || !$("#dbKey")) return;       // a newer choice
      if (!regions.some(r => r.key === picked.key)) picked.key = regions[0]?.key ?? "";
      $("#dbKey").innerHTML = regions.map(r => `<option value="${esc(r.key)}"${r.key === picked.key ? " selected" : ""}>${r.length} hidden: residues ${r.first}–${r.last}</option>`).join("");
      showRegion(queries);
    } catch (error) { regionFailed(error); }
  }

  async function showRegion(queries) {
    const { key } = picked;
    try {
      const r = await getJSON("/api/live/region?key=" + encodeURIComponent(key));
      if (key !== picked.key || !$("#dbRegion")) return;
      $("#dbRegion").innerHTML = `<div class="body"><p><b>Hidden:</b> <span class="mono">${r.hidden.map(h => `${esc(h.type)} ${h.residue}`).join(" · ")}</span></p><p><b>${r.neighbours.length} known residues</b> are within 8 Å of a hidden residue that is 5 or more steps away along the chain.</p></div><div class="scroll short"><table class="data"><thead><tr><th>Residue</th><th class="left">Type</th><th>Closest, Å</th></tr></thead><tbody>${r.neighbours.map(n => `<tr><td>${n.residue}</td><td class="left">${esc(n.type)}</td><td>${num(n.closest, 1)}</td></tr>`).join("")}</tbody></table></div>${ran(queries.neighbours, `$gap = '${key}'`)}`;
    } catch (error) { regionFailed(error); }
  }

  function regionFailed(error) {
    if ($("#dbRegion")) $("#dbRegion").innerHTML = `<div class="body"><p class="warning">${esc(error.message)}</p>${again}</div>`;
    $("#dbRegion [data-again]")?.addEventListener("click", database);
  }

  async function database() {
    loading("database");
    try {
      const [d, live] = await Promise.all([fetchOnce("/api/database"), getJSON("/api/live")]);   // live: never cached
      if (live.connected && !live.proteins.includes(picked.entry)) picked.entry = live.proteins[0];
      page("database").innerHTML = `<div class="sheet">` +
        panel("Graph model", `<div class="body">${schema()}</div>`, "wide7", "Neo4j") +
        (live.connected ? storedPanel(live) + regionPanel(live) + leakPanel(live) + comparisonPanel(live)
                        : expectedPanel(d) + offlinePanel(live.reason)) +
        panel("What the database is for", `<div class="body"><ul><li><b>Keeping related proteins together:</b> family links define groups, and each group goes wholly to training, validation or testing.</li><li><b>Exploring structures:</b> residues, chain order and contacts can be queried and drawn.</li><li><b>Studying errors:</b> methods are compared on shared Gap nodes, so results can be joined with what surrounds each gap.</li><li><b>Not used by the model:</b> training reads the coordinate files directly. A script could do these jobs on this small set; the database keeps the relationships in one queryable place.</li></ul></div>`) +
        panel("Queries", QUERIES.map(([title, about, query], i) => `<div class="query"><header><b>${title}</b><button type="button" class="small" data-q="${i}">Copy</button></header><p>${about}</p><pre class="cypher" id="q${i}">${esc(query)}</pre></div>`).join(""), "", "paste into the Query tool of Neo4j Desktop") +
        `</div>`;
      page("database").querySelectorAll("button[data-q]").forEach(b => b.onclick = () => {
        const select = () => { const range = document.createRange(); range.selectNodeContents($("#q" + b.dataset.q)); getSelection().removeAllRanges(); getSelection().addRange(range); b.textContent = "Selected: press Ctrl+C"; };
        navigator.clipboard?.writeText(QUERIES[+b.dataset.q][2]).then(() => { b.textContent = "Copied"; }, select) ?? select();
        setTimeout(() => { b.textContent = "Copy"; }, 2500);
      });
      page("database").querySelectorAll("[data-again]").forEach(b => b.onclick = () => { b.textContent = "Reading…"; database(); });
      if (live.connected) {
        $("#dbEntry").onchange = e => { picked.entry = e.target.value; showRegions(live.queries); };
        $("#dbKey").onchange = e => { picked.key = e.target.value; showRegion(live.queries); };
        showRegions(live.queries);
      }
    } catch (error) { failed("database", error); }
  }

  TABS.overview = { show: overview, resize: overview };
  TABS.data = { show: data };
  TABS.results = { show: results, resize: results };
  TABS.database = { show: database };
})();
