// One line chart: hairline grid, crosshair, a tooltip listing every series.
import { h, s, num } from "./util.js";

const PAD = { top: 8, right: 10, bottom: 20, left: 46 };

function ticks(lo, hi, count) {
  const raw = (hi - lo) / count;
  const base = 10 ** Math.floor(Math.log10(raw));
  const step = [1, 2, 5, 10].map((m) => m * base).find((v) => v >= raw * 0.999);
  const out = [];
  for (let i = Math.ceil(lo / step - 1e-6); i * step <= hi + step * 1e-6; i++) out.push(Number((i * step).toPrecision(12)));
  return out;
}

// `step` is the distance between ticks: labels need enough digits to differ.
function tickText(value, max, step) {
  if (max >= 1e4 && step >= max / 1000 && value !== 0) {
    const [size, unit] = max >= 1e9 ? [1e9, "B"] : max >= 1e6 ? [1e6, "M"] : [1e3, "K"];
    return `${Number((value / size).toPrecision(4))}${unit}`;
  }
  if (max >= 1000 && max < 1e7) {
    return value.toLocaleString("en-US", { maximumFractionDigits: step < 1 ? 2 : 0 });
  }
  if (max >= 1e-3 && max < 1000) return String(Number(value.toFixed(Math.max(0, Math.ceil(-Math.log10(step)) + 1))));
  return num(value);
}

const gap = (values) => (values.length > 1 ? Math.abs(values[1] - values[0]) : Math.abs(values[0]) || 1);

// Exponential moving average, corrected for its start.
function smoothed(values, weight) {
  let mean = 0, mass = 0;
  return values.map((v) => {
    if (v === null) return null;
    mean = mean * weight + v * (1 - weight);
    mass = mass * weight + (1 - weight);
    return mean / mass;
  });
}

function nearest(xs, x) {
  let lo = 0, hi = xs.length - 1;
  while (hi - lo > 1) { const mid = (lo + hi) >> 1; if (xs[mid] < x) lo = mid; else hi = mid; }
  return Math.abs(xs[lo] - x) <= Math.abs(xs[hi] - x) ? lo : hi;
}

/**
 * series: [{ name, color, x: [], y: [] }], null y = gap.
 * options: smooth (0..1), log, xText(x), mark (x of a playhead),
 *          given (x before which frames were given), onPick(x), label.
 */
export class LineChart {
  constructor() {
    this.el = h("div", { class: "chart" });
    this.tip = h("div", { class: "tip", hidden: true });
    this.series = [];
    this.options = {};
    new ResizeObserver(() => this.draw()).observe(this.el);
    this.el.addEventListener("pointermove", (e) => this.hover(e));
    this.el.addEventListener("pointerleave", () => this.leave());
    this.el.addEventListener("click", (e) => {
      const x = this.at(e);
      if (x !== null) this.options.onPick?.(x);
    });
  }

  set(series, options = {}) {
    this.series = series;
    this.options = options;
    this.draw();
  }

  mark(x) {
    this.options.mark = x;
    if (!this.playhead) return;
    const px = this.px(Math.max(this.range[0], Math.min(this.range[1], x)));
    this.playhead.setAttribute("x1", px);
    this.playhead.setAttribute("x2", px);
  }

  draw() {
    const width = this.el.clientWidth, height = this.el.clientHeight;
    if (!width || !height) return;
    const { smooth = 0, log = false, label = "" } = this.options;
    this.playhead = null;
    this.lines = this.series
      .filter((line) => line.x.length)
      .map((line) => ({ ...line, shown: smooth ? smoothed(line.y, smooth) : line.y }));
    const xs = this.lines.flatMap((l) => [l.x[0], l.x.at(-1)]);
    const usable = (v) => v !== null && v !== undefined && (!log || v > 0);
    const ys = this.lines.flatMap((l) => l.y).filter(usable);
    if (!ys.length) {
      this.lines = [];
      const why = log && this.series.some((l) => l.x.length) ? "No positive values for a log axis" : "No finite values yet";
      this.el.replaceChildren(h("div", { class: "empty" }, why));
      return;
    }
    let x0 = Math.min(...xs), x1 = Math.max(...xs);
    if (x0 === x1) { x0 -= 0.5; x1 += 0.5; }
    const f = log ? Math.log10 : (v) => v;
    let y0 = Infinity, y1 = -Infinity;
    for (const v of ys) { const t = f(v); if (t < y0) y0 = t; if (t > y1) y1 = t; }
    const room = (y1 - y0) * 0.06 || Math.abs(y1) * 0.1 || 1;
    y0 -= room; y1 += room;
    const w = width - PAD.left - PAD.right, hgt = height - PAD.top - PAD.bottom;
    this.px = (x) => PAD.left + ((x - x0) / (x1 - x0)) * w;
    this.py = (y) => PAD.top + (1 - (f(y) - y0) / (y1 - y0)) * hgt;
    this.range = [x0, x1];

    const svg = s("svg", { role: "img", "aria-label": label });
    const given = this.options.given;
    if (given !== undefined && given > x0) {
      svg.append(s("rect", { class: "given", x: PAD.left, y: PAD.top, width: this.px(given) - PAD.left, height: hgt }));
    }
    let rows = ticks(y0, y1, 4);
    if (log) {
      rows = rows.filter(Number.isInteger).map((t) => 10 ** t);
      if (rows.length < 2) rows = ticks(10 ** y0, 10 ** y1, 3).filter((v) => v > 0);
    }
    const top = Math.max(...rows.map(Math.abs));
    for (const v of rows) {
      const y = this.py(v);
      svg.append(
        s("line", { class: "gridline", x1: PAD.left, x2: width - PAD.right, y1: y, y2: y }),
        s("text", { x: PAD.left - 6, y: y + 4, "text-anchor": "end" }, log ? num(v) : tickText(v, top, gap(rows))),
      );
    }
    const columns = x1 - x0 === 1 && !Number.isInteger(x0) ? [(x0 + x1) / 2] // a single point
      : ticks(x0, x1, Math.max(2, Math.floor(w / 64)));
    for (const v of columns) {
      svg.append(s("text", { x: this.px(v), y: height - 5, "text-anchor": "middle" }, tickText(v, x1, gap(columns))));
    }
    for (const line of this.lines) {
      const path = (values, opacity) => {
        let d = "", pen = false;
        values.forEach((v, i) => {
          if (!usable(v)) { pen = false; return; }
          d += `${pen ? "L" : "M"}${this.px(line.x[i]).toFixed(1)} ${this.py(v).toFixed(1)}`;
          pen = true;
        });
        svg.append(s("path", { d, style: `stroke:${line.color};opacity:${opacity}` }));
      };
      if (smooth) path(line.y, 0.22);
      path(line.shown, 1);
      if (line.x.length === 1 && usable(line.shown[0])) {
        svg.append(s("circle", { cx: this.px(line.x[0]), cy: this.py(line.shown[0]), r: 4, style: `fill:${line.color}` }));
      }
    }
    if (this.options.mark !== undefined) {
      this.playhead = s("line", { class: "mark", y1: PAD.top, y2: PAD.top + hgt });
      svg.append(this.playhead);
      this.mark(this.options.mark);
    }
    this.cross = s("g");
    svg.append(this.cross);
    this.el.replaceChildren(svg, this.tip);
    if (this.pointer !== undefined) this.show(this.pointer);
  }

  at(event) {
    if (!this.lines?.length) return null;
    const box = this.el.getBoundingClientRect();
    const t = (event.clientX - box.left - PAD.left) / (box.width - PAD.left - PAD.right);
    const [x0, x1] = this.range;
    return x0 + Math.min(1, Math.max(0, t)) * (x1 - x0);
  }

  hover(event) {
    const x = this.at(event);
    if (x !== null) this.show(x);
  }

  leave() {
    this.pointer = undefined;
    this.tip.hidden = true;
    this.cross?.replaceChildren();
  }

  show(x) {
    this.pointer = x;
    const all = this.lines.map((line) => ({ line, i: nearest(line.x, x) }));
    const snap = all.map(({ line, i }) => line.x[i]).reduce((a, b) => (Math.abs(b - x) < Math.abs(a - x) ? b : a));
    const px = this.px(snap), height = this.el.clientHeight;
    this.cross.replaceChildren(s("line", { class: "cross", x1: px, x2: px, y1: PAD.top, y2: height - PAD.bottom }));
    const rows = [];
    const reach = (this.range[1] - this.range[0]) * 0.03;
    for (const { line, i } of all) {
      if (Math.abs(line.x[i] - snap) > reach) continue; // this series has nothing here
      const value = line.shown[i];
      if (value !== null && (!this.options.log || value > 0)) {
        this.cross.append(s("circle", {
          cx: this.px(line.x[i]), cy: this.py(value), r: 4,
          style: `fill:${line.color};stroke:var(--bg);stroke-width:2`,
        }));
      }
      rows.push(h("div", {}, h("i", { class: "key", style: { background: line.color } }), h("b", {}, num(value)), h("span", {}, line.name)));
    }
    this.tip.replaceChildren(h("div", {}, h("span", {}, (this.options.xText ?? num)(snap))), ...rows);
    this.tip.hidden = false;
    const left = px + 12 + this.tip.offsetWidth > this.el.clientWidth ? px - 12 - this.tip.offsetWidth : px + 12;
    this.tip.style.left = `${Math.max(0, left)}px`;
    this.tip.style.top = `${PAD.top}px`;
  }
}

export function pane(title, chart, { legend = [], value = "" } = {}) {
  return h("div", { class: "pane" },
    h("header", {}, h("h3", {}, title), h("span", { class: "num" }, value)),
    legend.length > 1 && legendRow(legend),
    chart.el);
}

export function legendRow(series) {
  return h("div", { class: "legend" },
    series.map((l) => h("span", {}, h("i", { class: "key", style: { background: l.color } }), l.name)));
}
