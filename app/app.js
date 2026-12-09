"use strict";
/* Shared helpers and the tab router. Each tab registers itself in TABS. */
const $ = s => document.querySelector(s);
const LENGTHS = ["4", "8", "12"];
const css = name => getComputedStyle(document.documentElement).getPropertyValue(name).trim();
const esc = t => String(t).replace(/[&<>"]/g, c => ({ "&": "&amp;", "<": "&lt;", ">": "&gt;", '"': "&quot;" }[c]));
const num = (v, d = 2) => v == null || !isFinite(v) ? "–" : v.toFixed(d);
const int = v => v == null ? "–" : Math.round(v).toLocaleString("en-US");
function duration(s) {
  if (s == null || !isFinite(s)) return "–";
  s = Math.max(0, Math.round(s));
  return s < 60 ? s + " s" : Math.floor(s / 60) + " min " + String(s % 60).padStart(2, "0") + " s";
}
const rows = list => list.map(([k, v]) => `<tr><th>${esc(k)}</th><td>${esc(v)}</td></tr>`).join("");
const flagTags = flags => flags.map(f => `<span class="flag">${esc(f)}</span>`).join("");
const SPLIT_NAMES = { train: "training", validation: "validation", test: "test" };

async function getJSON(url) {
  const reply = await fetch(url, { cache: "no-store" });
  const body = await reply.json().catch(() => ({}));
  if (!reply.ok) throw new Error(body.error || "request failed (" + reply.status + ")");
  return body;
}

const TABS = {};
let currentTab = null;
function route() {
  const asked = location.hash.slice(1), name = TABS[asked] ? asked : "overview";
  if (currentTab === name || !TABS[name]) return;
  if (currentTab) TABS[currentTab].hide?.();
  document.querySelectorAll(".view").forEach(v => { v.hidden = v.id !== "view-" + name; });
  document.querySelectorAll("#tabs a").forEach(a => {
    a.classList.toggle("on", a.hash === "#" + name);
    a.toggleAttribute("aria-current", a.hash === "#" + name);
  });
  currentTab = name;
  if (typeof hideTip === "function") hideTip();
  TABS[name].show?.();
}
addEventListener("hashchange", route);
addEventListener("DOMContentLoaded", route);

let resizeTimer;
addEventListener("resize", () => { clearTimeout(resizeTimer); resizeTimer = setTimeout(() => TABS[currentTab]?.resize?.(), 150); });
