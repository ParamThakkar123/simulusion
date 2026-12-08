// The rollout viewer: what the world model imagined, next to what happened.
import { h, num, unitName, whole } from "./util.js";
import { LineChart, pane } from "./chart.js";

const DIFF_GAIN = 2;
const THUMB = 56;
const REAL = "var(--s1)", MODEL = "var(--s2)", COPY = "var(--ref)";

const images = new Map();
function image(url) {
  if (!images.has(url)) {
    if (images.size > 120) images.delete(images.keys().next().value);
    images.set(url, new Promise((resolve, reject) => {
      const img = new Image();
      img.onload = () => resolve(img);
      img.onerror = () => { images.delete(url); reject(new Error("A rollout image could not be loaded.")); };
      img.src = url;
    }));
  }
  return images.get(url);
}

// PSNR against the imagined step, averaged over a recording's clips.
export class HorizonPane {
  constructor() { this.chart = new LineChart(); }

  pane(record) {
    const x = record.psnr.map((_, i) => i + 1);
    const lines = [
      { name: "Imagined", color: MODEL, x, y: record.psnr },
      { name: "Copy last frame", color: COPY, x, y: record.psnr_copy },
    ];
    const el = pane(`PSNR by imagined step, newest recording (dB)`, this.chart, { legend: lines });
    this.chart.set(lines, { xText: (v) => `Imagined step ${v}`, label: "PSNR by imagined step" });
    return el;
  }
}

export class RolloutView {
  constructor(onStep) {
    this.el = h("div");
    this.onStep = onStep;
    this.clip = 0;
    this.frame = null;
    this.fps = 8;
    this.playing = false;
    this.records = [];
    this.moments = [];
  }

  close() { this.pause(); this.run = this.key = null; }

  // `dir` chooses a recording; null follows the newest one.
  async update(run, records, dir) {
    const record = records.find((r) => r.dir === dir) ?? records.at(-1);
    const key = `${run}|${record.dir}|${record.time}|${records.length}`;
    if (key === this.key) return;
    this.key = key;
    if (run !== this.run) { this.clip = 0; this.frame = null; }
    this.run = run;
    this.records = records;
    this.record = record;
    this.clip = Math.min(this.clip, record.clips.length - 1);
    await this.build();
  }

  url(record, file) {
    return `api/image?${new URLSearchParams({ run: this.run, dir: record.dir, file, v: record.time })}`;
  }

  // Where frame t of a sheet sits.
  cell(t, record = this.record) {
    const [H, W] = record.frame, { columns } = record.clips[0];
    return [(t % columns) * W, Math.floor(t / columns) * H, W, H];
  }

  async build() {
    const { key, record } = this, clip = record.clips[this.clip];
    let real, model;
    try {
      [real, model] = await Promise.all([image(this.url(record, clip.real)), image(this.url(record, clip.model))]);
    } catch (error) {
      if (key === this.key) { this.key = null; this.el.replaceChildren(h("p", { class: "muted" }, error.message)); }
      return;
    }
    if (key !== this.key || clip !== this.record.clips[this.clip]) return; // superseded while loading
    Object.assign(this, { real, model, total: record.context + record.horizon });
    const [H, W] = record.frame;
    this.frame = Math.min(this.frame ?? record.context, this.total - 1);
    this.screens = ["Real", "Imagined", `Difference ×${DIFF_GAIN}`].map((name) => {
      const canvas = h("canvas", { width: W, height: H, role: "img", "aria-label": name });
      const note = h("span", { class: "muted num" });
      return { canvas, note, el: h("figure", {}, h("figcaption", {}, name, note), canvas) };
    });
    this.slider = h("input", {
      type: "range", min: "0", max: String(this.total - 1), "aria-label": "Frame",
      oninput: () => { this.pause(); this.seek(Number(this.slider.value)); },
    });
    this.position = h("span", { class: "num" });
    this.button = h("button", { type: "button", onclick: () => (this.playing ? this.pause() : this.play()) }, this.playing ? "Pause" : "Play");
    const speed = h("select", { "aria-label": "Frames per second", onchange: () => { this.fps = Number(speed.value); } },
      [4, 8, 15, 30].map((v) => h("option", { value: String(v), selected: v === this.fps }, `${v} fps`)));

    const source = {
      validation: "held-out episodes",
      replay: "the newest replay episodes, which the model may have trained on",
    }[record.source] ?? "recorded clips";
    const actions = record.action.latent ? "the latent actions it infers from the real clip" : "the recorded actions";
    const parts = [
      this.controls(),
      record.actions_clipped > 0 && h("div", { class: "alert warn", style: { margin: "0 0 12px" } },
        `${num(100 * record.actions_clipped)}% of the action values in these clips lie outside ` +
        `[${record.action.low}, ${record.action.high}], the range this model accepts, and were clipped. ` +
        "Rescale the dataset's actions to that range, or the model imagines with the wrong ones."),
      h("div", { class: "player" }, this.screens.map((x) => x.el)),
      h("div", { class: "transport" }, this.button, this.slider, this.position, speed),
      h("p", { class: "muted", style: { margin: "0 0 12px", maxWidth: "80ch" } },
        `The model sees the first ${record.context} real frames, then imagines ${record.horizon} more ` +
        `from ${actions}. Clips come from ${source}.`),
      this.strips(),
      this.charts(clip),
      this.history(),
    ];
    this.el.replaceChildren(...parts.filter(Boolean));
    this.seek(this.frame);
  }

  controls() {
    const { records, record } = this, at = records.indexOf(record);
    const go = (i) => this.onStep(i === records.length - 1 ? null : records[i].dir);
    const slider = h("input", {
      type: "range", min: "0", max: String(records.length - 1), "aria-label": "Recording",
      disabled: records.length < 2, onchange: () => go(Number(slider.value)),
    });
    slider.value = String(at);
    const pick = h("select", { "aria-label": "Clip", onchange: () => { this.clip = Number(pick.value); this.build(); } },
      record.clips.map((_, i) => h("option", { value: String(i), selected: i === this.clip }, `Clip ${i + 1}`)));
    return h("div", { class: "controls" },
      h("button", { type: "button", disabled: at === 0, onclick: () => go(at - 1) }, "Earlier"),
      slider,
      h("button", { type: "button", disabled: at === records.length - 1, onclick: () => go(at + 1) }, "Later"),
      h("span", { class: "num" }, `After ${whole(record.step)} ${unitName(record.unit)}`,
        h("span", { class: "muted" }, ` (recording ${at + 1} of ${records.length})`)),
      pick);
  }

  strips() {
    const { context, frame: [H, W] } = this.record, gap = 2;
    const w = Math.round((THUMB * W) / H);
    const row = (name, sheet) => {
      const canvas = h("canvas", {
        width: this.total * (w + gap), height: THUMB + 4, "aria-hidden": "true",
        onclick: (e) => { this.pause(); this.seek(Math.min(this.total - 1, Math.floor(e.offsetX / (w + gap)))); },
      });
      const g = canvas.getContext("2d");
      for (let t = 0; t < this.total; t++) {
        g.globalAlpha = t < context ? 0.4 : 1; // given, not imagined
        const [source, at] = sheet(t);
        g.drawImage(source, ...this.cell(at), t * (w + gap), 0, w, THUMB);
      }
      return [h("span", {}, name), canvas];
    };
    return h("div", { class: "strip-wrap" }, h("div", { class: "strip" },
      row("Real", (t) => [this.real, t]),
      row("Imagined", (t) => (t < context ? [this.real, t] : [this.model, t - context]))));
  }

  charts(clip) {
    const { context, horizon, action } = this.record;
    const steps = Array.from({ length: horizon }, (_, i) => context + i + 1); // frames, counted from 1
    this.plots = [];
    const plot = (title, lines, options = {}) => {
      const chart = new LineChart();
      chart.set(lines, {
        mark: this.frame + 1, xText: (v) => `Frame ${v}`, label: title,
        onPick: (x) => { this.pause(); this.seek(Math.round(x) - 1); }, ...options,
      });
      this.plots.push(chart);
      return pane(title, chart, { legend: lines });
    };
    const panes = [plot("PSNR of this clip (dB)", [
      { name: "Imagined", color: MODEL, x: steps, y: clip.psnr },
      { name: "Copy last frame", color: COPY, x: steps, y: clip.psnr_copy },
    ])];
    // Reward and action i belong to the transition from frame i + 1 to i + 2.
    const into = (values) => values.map((_, i) => i + 2);
    if (clip.reward_real && clip.reward_model) {
      panes.push(plot("Reward on arriving at each frame", [
        { name: "Real", color: REAL, x: into(clip.reward_real), y: clip.reward_real },
        { name: "Predicted", color: MODEL, x: steps, y: clip.reward_model },
      ], { given: context + 0.5 }));
    }
    const dims = Array.isArray(clip.actions[0]) ? clip.actions[0].length : 1;
    const shown = Math.min(dims, 5);
    const lines = Array.from({ length: shown }, (_, d) => ({
      name: dims > 1 ? `Dimension ${d + 1}` : "Action", color: `var(--s${d + 1})`,
      x: into(clip.actions), y: clip.actions.map((a) => (Array.isArray(a) ? a[d] : a)),
    }));
    const what = action.kind === "discrete" ? `${action.latent ? "Latent action" : "Action"} index` : "Action";
    panes.push(plot(`${what} leading to each frame${dims > shown ? ` (first ${shown} of ${dims})` : ""}`, lines, { given: context + 0.5 }));
    return h("section", {}, h("div", { class: "grid" }, panes));
  }

  // The same moment as imagined at each recording. Only held-out clips are
  // the same from one recording to the next.
  history() {
    this.moments = [];
    const { records, record } = this;
    if (record.source !== "validation") return null;
    const same = records.filter((r) => r.source === "validation" && r.context === record.context &&
      r.horizon === record.horizon && r.clips.length > this.clip);
    if (same.length < 2) return null;
    const count = Math.min(8, same.length);
    const picks = Array.from({ length: count }, (_, i) => same[Math.round((i * (same.length - 1)) / (count - 1))]);
    const cells = picks.map((r) => {
      const canvas = h("canvas", { width: r.frame[1], height: r.frame[0], "aria-hidden": "true" });
      this.moments.push({ record: r, canvas });
      return h("button", {
        type: "button", "aria-pressed": String(r === record), title: `Show the recording at ${whole(r.step)}`,
        onclick: () => this.onStep(r === records.at(-1) ? null : r.dir),
      }, canvas, whole(r.step));
    });
    this.momentTitle = h("h2");
    return h("section", {}, this.momentTitle, h("div", { class: "history" }, cells));
  }

  seek(t) {
    this.frame = t;
    const { context } = this.record, imagined = t >= context;
    this.slider.value = String(t);
    this.position.textContent = `Frame ${t + 1} of ${this.total}`;
    const [real, model, diff] = this.screens;
    const draw = ({ canvas }, source, at) => {
      const g = canvas.getContext("2d", { willReadFrequently: true });
      g.drawImage(source, ...this.cell(at), 0, 0, canvas.width, canvas.height);
      return g.getImageData(0, 0, canvas.width, canvas.height);
    };
    const a = draw(real, this.real, t);
    const b = imagined ? draw(model, this.model, t - context) : draw(model, this.real, t);
    for (let i = 0; i < a.data.length; i += 4) {
      let d = 0;
      for (let c = 0; c < 3; c++) d += Math.abs(a.data[i + c] - b.data[i + c]) / 3;
      a.data[i] = a.data[i + 1] = a.data[i + 2] = Math.min(255, d * DIFF_GAIN);
    }
    diff.canvas.getContext("2d").putImageData(a, 0, 0);
    model.note.textContent = imagined ? `step ${t - context + 1}` : "given";
    diff.note.textContent = imagined ? `${num(this.record.clips[this.clip].psnr[t - context])} dB` : "";
    for (const chart of this.plots) chart.mark(t + 1);
    this.drawMoments(t);
  }

  async drawMoments(t) {
    if (!this.moments.length) return;
    const { moments, clip } = this, step = Math.max(0, t - this.record.context);
    this.momentTitle.textContent = `Imagined step ${step + 1}, as training went on (${unitName(this.record.unit)})`;
    await Promise.all(moments.map(async ({ record, canvas }) => {
      const sheet = await image(this.url(record, record.clips[clip].model)).catch(() => null);
      if (sheet && moments === this.moments && this.frame === t) {
        canvas.getContext("2d").drawImage(sheet, ...this.cell(step, record), 0, 0, canvas.width, canvas.height);
      }
    }));
  }

  play() {
    this.playing = true;
    this.button.textContent = "Pause";
    let last = performance.now();
    const tick = (now) => {
      if (!this.playing) return;
      if (now - last >= 1000 / this.fps) {
        last = now;
        this.seek((this.frame + 1) % this.total);
      }
      requestAnimationFrame(tick);
    };
    requestAnimationFrame(tick);
  }

  pause() {
    this.playing = false;
    if (this.button) this.button.textContent = "Play";
  }
}
