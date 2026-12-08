// State, polling and the views. The URL hash holds what is being looked at, so
// a link or a reload brings it back.
import { api, bytes, duration, h, num, pattern, s, unitName, whole } from "./util.js";
import { LineChart, legendRow, pane } from "./chart.js";
import { HorizonPane, RolloutView } from "./rollouts.js";

const $ = (id) => document.getElementById(id);
const POLL_MS = 3000;
const MAX_RUNS = 5;
const TABS = { overview: "Overview", rollouts: "Rollouts", metrics: "Metrics", config: "Config", logs: "Logs" };
const SECTIONS = ["Return", "Imagination", "World model", "Policy", "Optimisation", "Data and speed", "Other"];
const STATES = {
  running: ["Running", "M2 1l7 4-7 4z"],
  finished: ["Finished", "M1 5l3 3 5-6"],
  failed: ["Failed", "M2 2l6 6M8 2l-6 6"],
  interrupted: ["Interrupted", "M3 1v8M7 1v8"],
  silent: ["No signal", "M5 1v5M5 8.5v.5"],
  ended: ["Ended", "M2 2h6v6H2z"],
};

const state = {
  runs: [], roots: [], loaded: false,
  run: null, compare: [], tab: "overview", rollout: null,
  slots: new Map(), // run id -> series colour, kept while the run is shown
  filter: "", metric: "", smooth: 0, log: false, axis: "step", table: false,
  metrics: new Map(), rollouts: new Map(), tail: 256 * 1024,
};

const selected = () => [state.run, ...state.compare].filter(Boolean);
const byId = (id) => state.runs.find((r) => r.id === id);
const color = (id) => `var(--s${(state.slots.get(id) ?? 0) + 1})`;

// ------------------------------------------------------------ navigation

function readHash() {
  const q = new URLSearchParams(location.hash.slice(1));
  state.run = q.get("run");
  state.compare = q.getAll("with").filter((id) => id !== state.run).slice(0, MAX_RUNS - 1);
  state.tab = q.get("tab") in TABS ? q.get("tab") : "overview";
  state.rollout = q.get("rollout");
  assignSlots();
}

function go(change) {
  Object.assign(state, change);
  const q = new URLSearchParams();
  if (state.run) q.set("run", state.run);
  for (const id of state.compare) q.append("with", id);
  q.set("tab", state.tab);
  if (state.rollout) q.set("rollout", state.rollout);
  history.replaceState(null, "", `#${q}`);
  assignSlots();
  render();
  refresh();
}

function assignSlots() {
  const shown = selected();
  for (const id of [...state.slots.keys()]) if (!shown.includes(id)) state.slots.delete(id);
  for (const id of shown) {
    if (state.slots.has(id)) continue;
    const used = new Set(state.slots.values());
    state.slots.set(id, [0, 1, 2, 3, 4].find((i) => !used.has(i)));
  }
}

// --------------------------------------------------------------- polling

let busy = false, again = false;
async function refresh() {
  if (busy) { again = true; return; }
  busy = true;
  try {
    const { runs, roots } = await api("runs");
    Object.assign(state, { runs, roots, loaded: true });
    if (!byId(state.run)) {
      state.run = runs[0]?.id ?? null;
      state.rollout = null;
    }
    state.compare = state.compare.filter((id) => byId(id) && id !== state.run);
    assignSlots();
    await Promise.all(selected().map(loadMetrics));
    const run = byId(state.run);
    if (run?.rollouts) state.rollouts.set(run.id, (await api("rollouts", { run: run.id })).rollouts);
    $("offline").hidden = true;
  } catch (error) {
    // A run can vanish between two requests; anything else is the server.
    if (error.status !== 404) $("offline").hidden = false;
  }
  busy = false;
  render();
  if (again) { again = false; refresh(); }
}

async function loadMetrics(id) {
  const have = state.metrics.get(id);
  const got = await api("metrics", { run: id, version: have?.version ?? "" });
  if (!got.unchanged) state.metrics.set(id, got);
}

// --------------------------------------------------------------- sidebar

function stateChip(name) {
  const [label, path] = STATES[name] ?? [name, ""];
  const solid = name === "running" || name === "ended";
  return h("span", { class: `state ${name}` },
    s("svg", { viewBox: "0 0 10 10", "aria-hidden": "true" },
      s("path", { d: path, fill: solid ? "currentColor" : "none", stroke: "currentColor", "stroke-width": "1.6" })),
    label);
}

function renderSidebar() {
  const filter = pattern(state.filter);
  const runs = state.runs.filter((r) => !filter || filter.test(`${r.name} ${r.task} ${r.state}`));
  const focused = document.activeElement?.dataset?.focus;
  $("runs").replaceChildren(...runs.map((run) => {
    const main = run.id === state.run, extra = state.compare.includes(run.id);
    const full = !extra && !main && selected().length >= MAX_RUNS;
    const toggle = () => go({ compare: extra ? state.compare.filter((id) => id !== run.id) : [...state.compare, run.id] });
    const live = run.state === "running" && run.budget;
    return h("li", { class: main ? "on" : "" },
      h("input", {
        type: "checkbox", checked: main || extra, disabled: main || full, onchange: toggle, "data-focus": `c${run.id}`,
        "aria-label": `Compare ${run.name}`, title: full ? `At most ${MAX_RUNS} runs at once` : "Compare with the open run",
      }),
      h("button", {
        type: "button", title: run.path, "aria-current": main ? "true" : null, "data-focus": `r${run.id}`,
        onclick: () => go({ run: run.id, compare: state.compare.filter((id) => id !== run.id), rollout: null }),
      },
        h("span", { class: "name" },
          (main || extra) && selected().length > 1 && h("i", { class: "key", style: { background: color(run.id) } }), run.name),
        h("span", { class: "meta" }, stateChip(run.state),
          h("span", { class: "num" }, live
            ? `${Math.min(100, Math.floor((100 * run.progress) / run.budget))}%`
            : `${duration(run.now - run.updated) || "0s"} ago`))));
  }));
  if (focused) document.querySelector(`[data-focus="${CSS.escape(focused)}"]`)?.focus({ preventScroll: true });
  $("roots").textContent = state.runs.length && !runs.length ? "No run matches the filter." : state.roots.join(", ");
}

// ---------------------------------------------------------------- header

const last = (id, key) => state.metrics.get(id)?.series[key]?.value.at(-1);

function renderHead() {
  const run = byId(state.run);
  if (!run) { $("head").replaceChildren(); $("tabs").replaceChildren(); return; }
  const facts = [];
  const fact = (name, value, note) => facts.push(h("div", {}, h("dt", {}, name), h("dd", {}, value, note && h("small", {}, ` ${note}`))));
  const unit = unitName(run.unit), known = typeof run.progress === "number";
  if (known) fact("Progress", whole(run.progress), run.budget ? `of ${whole(run.budget)} ${unit}` : unit);
  const elapsed = run.updated - run.started, made = run.progress - run.start_progress;
  if (run.started && made > 0 && elapsed > 0) {
    const speed = made / elapsed, perSecond = speed >= 1;
    fact("Speed", num(perSecond ? speed : speed * 60), `${unit} per ${perSecond ? "second" : "minute"}`);
    if (run.state === "running" && run.budget) fact("Time left", duration(Math.max(0, run.budget - run.progress) / speed));
    else fact("Trained for", duration(elapsed));
  }
  if (run.headline) fact(run.headline.metric, num(run.headline.value));
  const psnr = last(run.id, "rollout/psnr"), copy = last(run.id, "rollout/psnr_copy");
  if (typeof psnr === "number" && typeof copy === "number") {
    const gain = psnr - copy;
    fact("Imagination PSNR", `${num(psnr)} dB`, `${num(Math.abs(gain))} dB ${gain >= 0 ? "above" : "below"} copying the last frame`);
  }
  const alerts = [];
  if (run.error) alerts.push(h("div", { class: "alert" }, `The run failed with ${run.error}. The traceback is under Logs.`));
  if (run.state === "silent") {
    alerts.push(h("div", { class: "alert warn" },
      `No update for ${duration(run.now - run.updated)}. The process may have been killed, or a single step is taking this long.`));
  }
  const broken = Object.entries(state.metrics.get(run.id)?.series ?? {}).filter(([, m]) => m.nonfinite);
  if (broken.length) {
    const [key, m] = broken.reduce((a, b) => (b[1].nonfinite.first < a[1].nonfinite.first ? b : a));
    const others = broken.length - 1;
    const more = others ? ` ${others} other metric${others > 1 ? "s" : ""} did too.` : "";
    alerts.push(h("div", { class: "alert" }, `${key} became NaN or infinite at ${whole(m.nonfinite.first)} ${unit}.${more}`));
  }
  const bar = run.budget && known && h("div", {
    class: "progress", role: "progressbar", "aria-label": "Progress",
    "aria-valuemin": "0", "aria-valuemax": String(run.budget), "aria-valuenow": String(run.progress),
  }, h("div", { style: { width: `${Math.min(100, (100 * run.progress) / run.budget)}%` } }));
  $("head").replaceChildren(...[
    h("div", { class: "title" }, h("h1", {}, run.name), stateChip(run.state),
      h("span", { class: "muted" }, [run.task, run.device].filter(Boolean).join(" on "))),
    h("dl", { class: "facts" }, facts), bar, ...alerts,
  ].filter(Boolean));
  if (!$("tabs").children.length) {
    $("tabs").replaceChildren(...Object.entries(TABS).map(([id, label]) =>
      h("button", { type: "button", "data-tab": id, onclick: () => go({ tab: id }) }, label)));
  }
  for (const button of $("tabs").children) {
    if (button.dataset.tab === state.tab) button.setAttribute("aria-current", "page");
    else button.removeAttribute("aria-current");
  }
  document.title = `${run.name} · Simulusion`;
}

// ---------------------------------------------------------------- charts

const charts = new Map(); // metric -> LineChart, kept so hovering survives a poll
const horizon = new HorizonPane();

function metricKeys(overview) {
  const keys = new Map();
  for (const id of selected()) {
    for (const [key, m] of Object.entries(state.metrics.get(id)?.series ?? {})) {
      if (!overview || m.overview) keys.set(key, m.section);
    }
  }
  const filter = overview ? null : pattern(state.metric);
  return [...keys].filter(([key]) => !filter || filter.test(key)).sort(([a], [b]) => a.localeCompare(b));
}

function lineOf(id, key, name, stroke) {
  const m = state.metrics.get(id)?.series[key];
  if (!m) return null;
  const x = state.axis === "step" ? m.step : m.time.map((t) => (t - m.time[0]) / 3600);
  return { name, color: stroke, x, y: m.value };
}

function metricPane(key) {
  const ids = selected(), single = ids.length === 1;
  let title = key;
  let lines = ids.map((id) => lineOf(id, key, single ? key : byId(id)?.name ?? id, color(id)));
  if (key === "rollout/psnr") {
    title = "Imagination PSNR over training (dB)";
    if (single) {
      lines = [
        lineOf(ids[0], key, "Imagined", "var(--s2)"),
        lineOf(ids[0], "rollout/psnr_copy", "Copy last frame", "var(--ref)"),
      ];
    }
  }
  lines = lines.filter(Boolean);
  if (!charts.has(key)) charts.set(key, new LineChart());
  const chart = charts.get(key), unit = unitName(byId(state.run)?.unit ?? "steps");
  chart.set(lines, {
    smooth: state.smooth, log: state.log, label: title,
    xText: state.axis === "step" ? (v) => `${whole(v)} ${unit}` : (v) => `${num(v)} hours`,
  });
  return pane(title, chart, { legend: single ? lines : [], value: single ? num(lines[0].y.at(-1)) : "" });
}

function chartControls(withFilter) {
  const smooth = h("input", {
    type: "range", min: "0", max: "0.98", step: "0.02",
    oninput: () => { state.smooth = Number(smooth.value); drawCharts(); },
  });
  smooth.value = String(state.smooth);
  const axis = h("select", { "aria-label": "Horizontal axis", onchange: () => { state.axis = axis.value; drawCharts(); } },
    h("option", { value: "step", selected: state.axis === "step" }, "By step"),
    h("option", { value: "time", selected: state.axis === "time" }, "By hours"));
  const check = (label, name) => h("label", {}, h("input", {
    type: "checkbox", checked: state[name], onchange: (e) => { state[name] = e.target.checked; drawCharts(); },
  }), label);
  const search = withFilter && h("input", {
    type: "search", placeholder: "Filter metrics, e.g. kl|recon", "aria-label": "Filter metrics",
    oninput: () => { state.metric = search.value; drawCharts(); },
  });
  if (search) search.value = state.metric;
  return h("div", { class: "controls" }, search, axis, h("label", {}, "Smooth", smooth),
    check("Log scale", "log"), withFilter && check("Table", "table"));
}

function drawCharts() {
  const body = $("charts");
  if (!body) return;
  const overview = state.tab === "overview", ids = selected();
  const keys = metricKeys(overview);
  if (!keys.length) {
    body.replaceChildren(h("div", { class: "empty-state" },
      !overview && state.metric ? "No metric matches the filter." : "No metrics yet. The first ones arrive after trainer.log_every steps."));
    return;
  }
  if (!overview && state.table) { body.replaceChildren(metricTable(keys, ids)); return; }
  const record = state.rollouts.get(state.run)?.at(-1);
  const parts = SECTIONS.map((name) => {
    const panes = keys
      .filter(([key, section]) => section === name && !(overview && key === "rollout/psnr_copy"))
      .sort(([a], [b]) => (b === "rollout/psnr") - (a === "rollout/psnr"))
      .map(([key]) => metricPane(key));
    if (overview && name === "Imagination" && record && ids.length === 1 && panes.length) panes.splice(1, 0, horizon.pane(record));
    return panes.length ? h("section", {}, h("h2", {}, name), h("div", { class: "grid" }, panes)) : null;
  });
  if (ids.length > 1) parts.unshift(legendRow(ids.map((id) => ({ name: byId(id)?.name ?? id, color: color(id) }))));
  body.replaceChildren(...parts.filter(Boolean));
}

function metricTable(keys, ids) {
  const rows = keys.flatMap(([key]) => ids.map((id) => {
    const m = state.metrics.get(id)?.series[key];
    if (!m) return null;
    const ok = m.value.filter((v) => v !== null);
    const cells = [m.value.at(-1), ok.length ? Math.min(...ok) : null, ok.length ? Math.max(...ok) : null];
    return h("tr", {}, h("td", {}, key), ids.length > 1 && h("td", {}, byId(id)?.name ?? id),
      cells.map((v) => h("td", { class: "num" }, num(v))), h("td", { class: "num" }, whole(m.step.at(-1))));
  }));
  return h("div", { class: "scroll" }, h("table", {},
    h("thead", {}, h("tr", {}, h("th", {}, "Metric"), ids.length > 1 && h("th", {}, "Run"),
      ["Last", "Lowest", "Highest", "Last step"].map((t) => h("th", { class: "num" }, t)))),
    h("tbody", {}, rows)));
}

// ----------------------------------------------------------------- views

const rolloutView = new RolloutView((dir) => go({ rollout: dir }));
let shownView = "";

// Build the frame of a view when it changes; fill in its data on every poll.
function renderView() {
  const run = byId(state.run), view = $("view");
  const key = run ? [state.tab, ...selected()].join("|") : "";
  const fresh = key !== shownView;
  shownView = key;
  if (!run) {
    view.replaceChildren(state.loaded ? h("div", { class: "empty-state" },
      h("h2", {}, "No runs here yet"),
      h("p", {}, "The dashboard is watching ", h("code", {}, state.roots.join(", ")), ". Start a run and it will appear:"),
      h("pre", { class: "box" }, "simulusion train --config dreamer")) : "");
    return;
  }
  if (state.tab !== "rollouts") rolloutView.pause();
  if (state.tab === "overview" || state.tab === "metrics") {
    if (fresh) view.replaceChildren(chartControls(state.tab === "metrics"), h("div", { id: "charts" }));
    drawCharts();
  } else if (state.tab === "rollouts") renderRollouts(view, run);
  else if (state.tab === "config") { if (fresh) renderConfig(view, key); }
  else renderLogs(view, fresh, key);
}

function renderRollouts(view, run) {
  const records = state.rollouts.get(run.id) ?? [];
  if (!records.length) {
    rolloutView.close();
    view.replaceChildren(run.rollouts ? "" : h("div", { class: "empty-state" },
      h("h2", {}, "No imagined rollouts recorded"),
      h("p", {}, "At every evaluation, a run re-imagines a few real clips and records the result here. It needs:"),
      h("ul", {},
        h("li", {}, "a task with a world model. DiT, I-JEPA and the VAE have none, and DreamerV3 is not supported yet"),
        h("li", {}, "held-out data, for tasks that train from a dataset: set ", h("code", {}, "data.val_fraction")),
        h("li", {}, h("code", {}, "trainer.eval_every"), " above 0, to record during training and not only at the end"),
        h("li", {}, h("code", {}, "trainer.rollout_clips"), " above 0 (the default is 2)"))));
    return;
  }
  if (!rolloutView.el.isConnected) view.replaceChildren(rolloutView.el);
  rolloutView.update(run.id, records, state.rollout);
}

async function renderConfig(view, key) {
  view.replaceChildren();
  const ids = selected();
  const configs = await Promise.all(ids.map((id) => api("config", { run: id }))).catch(() => null);
  if (key !== shownView) return;
  if (!configs) { view.replaceChildren(h("div", { class: "empty-state" }, "The config could not be read.")); return; }
  const [mine] = configs, { info } = mine;
  const parts = [];
  if (ids.length > 1) {
    const keys = [...new Set(configs.flatMap((c) => Object.keys(c.flat)))].sort();
    const differs = keys.filter((k) => new Set(configs.map((c) => c.flat[k])).size > 1);
    parts.push(h("section", {}, h("h2", {}, "Settings that differ"),
      differs.length ? h("div", { class: "scroll" }, h("table", {},
        h("thead", {}, h("tr", {}, h("th", {}, "Setting"), ids.map((id) =>
          h("th", {}, h("i", { class: "key", style: { background: color(id) } }), byId(id)?.name ?? id)))),
        h("tbody", {}, differs.map((k) => h("tr", {}, h("td", {}, h("code", {}, k)),
          configs.map((c) => h("td", {}, c.flat[k] === undefined ? h("span", { class: "muted" }, "not set") : h("code", {}, c.flat[k]))))))))
        : h("p", { class: "muted" }, "These runs have the same config.")));
  }
  const { git } = info;
  const facts = [
    ["Created", info.created], ["Device", info.device], ["GPU", (info.gpus ?? []).join(", ")], ["Precision", info.precision],
    ["Commit", git && `${git.commit.slice(0, 10)} on ${git.branch}${git.dirty ? ", with uncommitted changes" : ""}`],
    ["Packages", Object.entries(info.packages ?? {}).map(([k, v]) => `${k} ${v}`).join(", ")],
    ["Python", info.python], ["Platform", info.platform],
  ].filter(([, v]) => v);
  const command = (info.command ?? []).join(" ");
  const copy = h("button", {
    type: "button",
    onclick: async () => {
      try { await navigator.clipboard.writeText(command); copy.textContent = "Copied"; } catch { copy.textContent = "Copy failed"; }
      setTimeout(() => { copy.textContent = "Copy"; }, 1500);
    },
  }, "Copy");
  const block = (title, ...body) => h("section", {}, h("h2", {}, title), ...body);
  parts.push(h("div", { class: "split" },
    block(mine.file ?? "Config", mine.text ? h("pre", { class: "box" }, mine.text) : h("p", { class: "muted" }, "This run wrote no config file.")),
    h("div", {},
      command && block("Command", h("div", { class: "box command" }, h("code", {}, command), copy)),
      facts.length > 0 && block("Where it ran",
        h("table", {}, h("tbody", {}, facts.map(([k, v]) => h("tr", {}, h("th", { scope: "row" }, k), h("td", {}, v)))))),
      block("Checkpoints", mine.checkpoints.length
        ? h("table", {}, h("tbody", {}, mine.checkpoints.map((c) => h("tr", { title: c.path },
          h("td", {}, h("code", {}, c.name)), h("td", { class: "num" }, whole(c.progress)), h("td", { class: "num" }, bytes(c.bytes))))))
        : h("p", { class: "muted" }, "None on disk.")))));
  view.replaceChildren(...parts);
}

async function renderLogs(view, fresh, key) {
  if (fresh) { view.replaceChildren(); view.dataset.log = ""; }
  const log = await api("logs", { run: state.run, tail: state.tail }).catch(() => null);
  if (!log || key !== shownView) return;
  const version = `${key}|${log.size}|${log.start}|${log.traceback?.length}`;
  if (view.dataset.log === version) return;
  view.dataset.log = version;
  const old = view.querySelector(".log"), top = old?.scrollTop ?? 0;
  const follow = !old || old.scrollTop + old.clientHeight >= old.scrollHeight - 24;
  const parts = [];
  let box = null;
  if (log.traceback) parts.push(h("section", {}, h("h2", {}, "Traceback"), h("pre", { class: "box" }, log.traceback)));
  if (log.text) {
    box = h("pre", { class: "box log", tabindex: "0", "aria-label": "Log" }, log.text.split(/(?<=\n)/).map((line) => {
      const level = /^\S+ \S+ (WARNING|ERROR|CRITICAL) /.exec(line)?.[1];
      return level ? h("span", { class: level }, line) : line;
    }));
    parts.push(h("section", {}, h("h2", {}, "train.log"),
      log.start > 0 && h("div", { class: "controls" },
        h("button", { type: "button", onclick: () => { state.tail *= 4; renderView(); } }, "Load older lines"),
        h("span", { class: "muted" }, `Showing the last ${bytes(log.size - log.start)} of ${bytes(log.size)}`)),
      box));
  }
  if (!parts.length) {
    parts.push(h("div", { class: "empty-state" }, h("h2", {}, "No log"),
      h("p", {}, "Runs on the shared trainer write their messages to train.log. This one has none.")));
  }
  view.replaceChildren(...parts);
  if (box) box.scrollTop = follow ? box.scrollHeight : top;
}

function render() {
  renderSidebar();
  renderHead();
  renderView();
}

$("run-filter").addEventListener("input", (e) => { state.filter = e.target.value; renderSidebar(); });
addEventListener("hashchange", () => { readHash(); render(); refresh(); });
document.addEventListener("visibilitychange", () => { if (!document.hidden) refresh(); });
setInterval(() => { if (!document.hidden) refresh(); }, POLL_MS);
readHash();
refresh();
