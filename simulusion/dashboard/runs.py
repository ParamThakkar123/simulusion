"""Find run directories and read what they hold, without changing anything."""

from __future__ import annotations

import json
import math
import os
import re
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Optional, Sequence

import yaml

#: Metrics files, preferred first. The older entrypoints write the trainer's
#: own log under the second name, next to a family's ``metrics.jsonl``.
METRICS_NAMES = ("train_metrics.jsonl", "metrics.jsonl")
CONFIG_NAMES = ("run_config.yaml", "config.yaml")
#: A run that has not been heard from for this long is no longer called
#: running. One training step can take minutes (an IRIS epoch), so be patient.
SILENT_AFTER_S = 600.0
#: Runs without a ``status.json`` count as running if their metrics are this new.
FRESH_S = 120.0

_MAX_DEPTH = 4
_SKIP_DIRS = {"checkpoints", "ckpts", "world_model", "model", "rollouts", "wandb"}
_STEP_DIR = re.compile(r"step_\d+")
_IMAGE = re.compile(r"\d+_(real|model)\.png")

#: Section of a metric on the dashboard; the first matching pattern wins.
SECTIONS: tuple[tuple[str, str], ...] = (
    ("Imagination", r"^rollout/"),
    (
        "Optimisation",
        r"grad_norm|nonfinite|clipped|learning_rate|(^|[/_])lr$|loss_scale",
    ),
    ("Data and speed", r"(^|/)(time|throughput|system|replay)/|per_sec|elapsed"),
    ("Policy", r"actor|critic|value|policy|entropy|advantage"),
    ("World model", r"loss|nll|kl|recon|token|perplexity|codebook|mae|mse|psnr"),
    ("Return", r"reward|return|score|human_normalized|success"),
)
#: Metrics the overview leaves to the Metrics tab.
_DETAIL = re.compile(
    r"_(min|max|std)(_|$)|_clipped$|elapsed_s$|seed_|gpu_max|ram_(used|avail)"
)
#: The one number shown next to a run in the list, best first.
_HEADLINES = (
    r"^eval/.*(avg_reward|mean_reward|eval_reward|return|score|success)",
    r"^eval_avg_reward$",
    r"(train_avg_reward|avg_reward|mean_return)$",
    r"^eval/val_(model_)?loss$",
    r"^eval/val_",
    r"^train/(model_)?loss$",
    r"(^|/)[a-z_]*loss$",
)

_NOT_HEADLINE = re.compile(r"seed_|_(min|max|std)_|mae|actor|critic|value")


def section_of(metric: str) -> str:
    """The dashboard section a metric belongs to."""
    for name, pattern in SECTIONS:
        if re.search(pattern, metric):
            return name
    return "Other"


def in_overview(metric: str) -> bool:
    """Whether the overview charts ``metric`` (the Metrics tab charts all)."""
    return _DETAIL.search(metric) is None


@dataclass
class Series:
    """One metric over training; ``None`` marks a NaN or an infinity."""

    steps: list[float] = field(default_factory=list)
    times: list[float] = field(default_factory=list)
    values: list[Optional[float]] = field(default_factory=list)

    def append(self, step: float, when: float, value: Optional[float]) -> None:
        # A resumed run repeats steps it had logged before it stopped. What it
        # logs now replaces them.
        while self.steps and self.steps[-1] >= step:
            self.steps.pop()
            self.times.pop()
            self.values.pop()
        self.steps.append(step)
        self.times.append(when)
        self.values.append(value)

    def sampled(self, limit: int) -> dict[str, list]:
        """At most about ``limit`` points, keeping each bucket's extremes."""
        n = len(self.steps)
        keep: Iterable[int] = range(n)
        if n > limit:
            buckets = max(1, limit // 2)
            picked: set[int] = {0, n - 1}
            for b in range(buckets):
                lo, hi = b * n // buckets, (b + 1) * n // buckets
                finite = [i for i in range(lo, hi) if self.values[i] is not None]
                if finite:
                    picked.add(min(finite, key=lambda i: self.values[i] or 0.0))
                    picked.add(max(finite, key=lambda i: self.values[i] or 0.0))
                elif hi > lo:
                    picked.add(lo)
            keep = sorted(picked)
        return {
            "step": [self.steps[i] for i in keep],
            "time": [self.times[i] for i in keep],
            "value": [self.values[i] for i in keep],
        }


class MetricsLog:
    """A ``metrics.jsonl`` read incrementally: each refresh parses new lines."""

    def __init__(self, path: Path) -> None:
        self.path = path
        self._reset()

    def _reset(self) -> None:
        self.offset = 0
        self.rows = 0
        self.series: dict[str, Series] = {}

    def refresh(self) -> None:
        try:
            size = self.path.stat().st_size
            if size < self.offset:  # the file was started over
                self._reset()
            if size == self.offset:
                return
            with self.path.open("rb") as file:
                file.seek(self.offset)
                data = file.read()
        except OSError:
            return
        end = data.rfind(b"\n") + 1  # leave a half-written last line for later
        self.offset += end
        for line in data[:end].splitlines():
            try:
                row = json.loads(line)
            except ValueError:
                continue
            if isinstance(row, dict):
                self._add(row)

    def _add(self, row: dict[str, Any]) -> None:
        step = row.get("step", row.get("epoch", self.rows))
        when = row.get("time", 0.0)
        self.rows += 1
        if not _is_number(step) or not math.isfinite(step):
            return
        when = float(when) if _is_number(when) and math.isfinite(when) else 0.0
        for key, value in row.items():
            if key in ("step", "time", "epoch") or not _is_number(value):
                continue
            number = float(value)
            self.series.setdefault(key, Series()).append(
                step, when, number if math.isfinite(number) else None
            )


class Run:
    """One run directory."""

    def __init__(self, run_id: str, name: str, path: Path) -> None:
        self.id = run_id
        self.name = name
        self.path = path
        self.lock = threading.Lock()
        self._log: Optional[MetricsLog] = None
        self._rollouts: dict[tuple[str, int], dict[str, Any]] = {}

    # ------------------------------------------------------------- metrics

    def log(self) -> Optional[MetricsLog]:
        """The run's metrics, up to date. Call with :attr:`lock` held."""
        path = _first(self.path, METRICS_NAMES)
        if path is None:
            return None
        if self._log is None or self._log.path != path:
            self._log = MetricsLog(path)
        self._log.refresh()
        return self._log

    def metrics(self, version: str = "", limit: int = 600) -> dict[str, Any]:
        """Every series, or ``{"unchanged": True}`` if ``version`` is current."""
        with self.lock:
            log = self.log()
            if log is None:
                return {"version": "0", "series": {}}
            current = f"{log.path.name}:{log.offset}"
            if version == current:
                return {"version": current, "unchanged": True}
            series = {}
            for key in sorted(log.series):
                data = log.series[key]
                bad = [s for s, v in zip(data.steps, data.values) if v is None]
                series[key] = {
                    **data.sampled(limit),
                    "section": section_of(key),
                    "overview": in_overview(key),
                    "nonfinite": {"count": len(bad), "first": bad[0]} if bad else None,
                }
            return {"version": current, "series": series}

    # ------------------------------------------------------------- summary

    def summary(self) -> dict[str, Any]:
        status = _read_json(self.path / "status.json")
        info = _read_json(self.path / "run.json")
        now = time.time()
        with self.lock:
            log = self.log()
            headline = _headline(log)
            last_step = (
                max((s.steps[-1] for s in log.series.values() if s.steps), default=None)
                if log
                else None
            )
            changed = _mtime(log.path) if log else _mtime(self.path)
        if status:
            updated = float(status.get("updated") or changed)
            state = str(status.get("state", "ended"))
            if state == "running" and now - updated > SILENT_AFTER_S:
                state = "silent"
        else:
            updated = changed
            state = "running" if now - changed < FRESH_S else "ended"
        return {
            "id": self.id,
            "name": self.name,
            "path": str(self.path),
            "task": info.get("task") or "",
            "state": state,
            "error": status.get("error"),
            "progress": status.get("progress") if status else last_step,
            "start_progress": status.get("start_progress", 0),
            "budget": status.get("budget"),
            "unit": status.get("unit") or info.get("progress_unit") or "steps",
            "started": status.get("started"),
            "updated": updated,
            "now": now,
            "device": info.get("device"),
            "headline": headline,
            "rollouts": len(self._rollout_dirs()),
        }

    # -------------------------------------------------------------- config

    def config(self) -> dict[str, Any]:
        path = _first(self.path, CONFIG_NAMES)
        text = _read_text(path) if path else ""
        try:
            parsed = yaml.safe_load(text)
        except yaml.YAMLError:
            parsed = None
        return {
            "file": path.name if path else None,
            "text": text,
            "flat": _flatten(parsed) if isinstance(parsed, dict) else {},
            "info": _read_json(self.path / "run.json"),
            "checkpoints": self._checkpoints(),
        }

    def _checkpoints(self) -> list[dict[str, Any]]:
        out = []
        for folder in _subdirs(self.path / "checkpoints"):
            meta = _read_json(folder / "checkpoint.json")
            if meta:
                out.append(
                    {
                        "name": folder.name,
                        "path": str(folder),
                        "progress": meta.get("progress"),
                        "time": meta.get("time"),
                        "bytes": _tree_size(folder),
                    }
                )
        return sorted(out, key=lambda c: (c["progress"] or 0, c["name"]))

    # ---------------------------------------------------------------- logs

    def logs(self, tail: int = 256 * 1024) -> dict[str, Any]:
        """The last ``tail`` bytes of ``train.log``, cut at a line start."""
        path = self.path / "train.log"
        status = _read_json(self.path / "status.json")
        out: dict[str, Any] = {
            "text": "",
            "size": 0,
            "start": 0,
            "traceback": status.get("traceback"),
        }
        try:
            size = path.stat().st_size
            with path.open("rb") as file:
                start = max(0, size - max(1, tail))
                file.seek(start)
                data = file.read(size - start)
        except OSError:
            return out
        if start:
            cut = data.find(b"\n") + 1
            data, start = data[cut:], start + cut
        out.update(text=data.decode("utf-8", "replace"), size=size, start=start)
        return out

    # ------------------------------------------------------------ rollouts

    def _rollout_dirs(self) -> list[Path]:
        folders = [
            d for d in _subdirs(self.path / "rollouts") if _STEP_DIR.fullmatch(d.name)
        ]
        return sorted(folders, key=lambda d: int(d.name[5:]))

    def rollouts(self) -> list[dict[str, Any]]:
        """Every recording, oldest first, as written by the trainer."""
        out = []
        with self.lock:
            for folder in self._rollout_dirs():
                key = (folder.name, int(_mtime(folder / "rollout.json") * 1000))
                if key not in self._rollouts:
                    record = _read_json(folder / "rollout.json")
                    if not record.get("clips"):
                        continue
                    self._rollouts[key] = {**record, "dir": folder.name}
                out.append(self._rollouts[key])
        return out

    def rollout_image(self, folder: str, name: str) -> Optional[Path]:
        """A sprite sheet's path, or ``None`` for any other name."""
        if not (_STEP_DIR.fullmatch(folder) and _IMAGE.fullmatch(name)):
            return None
        path = self.path / "rollouts" / folder / name
        return path if path.is_file() else None


class RunStore:
    """The runs found under some directories.

    Args:
        roots: Directories holding run directories, at most four levels down,
            or run directories themselves.
    """

    def __init__(self, roots: Sequence[str | Path]) -> None:
        self.roots = [Path(r).resolve() for r in roots]
        self._runs: dict[str, Run] = {}
        self._lock = threading.Lock()
        self._scanned = 0.0

    def runs(self, max_age: float = 2.0) -> list[Run]:
        with self._lock:
            if time.monotonic() - self._scanned > max_age or not self._scanned:
                self._scan()
                self._scanned = time.monotonic()
            return list(self._runs.values())

    def get(self, run_id: str) -> Optional[Run]:
        self.runs(max_age=30.0)
        return self._runs.get(run_id)

    def _scan(self) -> None:
        found: dict[str, Run] = {}
        seen: set[Path] = set()
        for index, root in enumerate(self.roots):
            for path in _run_dirs(root):
                if path in seen:
                    continue
                seen.add(path)
                relative = path.relative_to(root).as_posix()
                name = path.name if relative == "." else relative
                run_id = f"{index}/{relative}"
                found[run_id] = self._runs.get(run_id) or Run(run_id, name, path)
        self._runs = found


def _run_dirs(root: Path) -> Iterable[Path]:
    """Directories under ``root`` with metrics or a status."""
    pending = [(root, 0)]
    while pending:
        folder, depth = pending.pop()
        try:
            entries = list(os.scandir(folder))
        except OSError:
            continue
        names = {e.name for e in entries}
        # Old runs left many folders holding only a config: nothing to show.
        if "status.json" in names or any(
            e.name in METRICS_NAMES and e.stat().st_size > 0 for e in entries
        ):
            yield folder
        if depth >= _MAX_DEPTH:
            continue
        for entry in entries:
            if (
                entry.is_dir(follow_symlinks=False)
                and entry.name not in _SKIP_DIRS
                and not entry.name.startswith(".")
            ):
                pending.append((Path(entry.path), depth + 1))


def _headline(log: Optional[MetricsLog]) -> Optional[dict[str, Any]]:
    if log is None:
        return None
    for pattern in _HEADLINES:
        for key in sorted(log.series):
            if re.search(pattern, key) and not _NOT_HEADLINE.search(key):
                return {"metric": key, "value": log.series[key].values[-1]}
    return None


def _is_number(value: Any) -> bool:
    return isinstance(value, (int, float))


def _first(folder: Path, names: Sequence[str]) -> Optional[Path]:
    for name in names:
        if (folder / name).is_file():
            return folder / name
    return None


def _read_text(path: Path) -> str:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""


def _read_json(path: Path) -> dict[str, Any]:
    """The file's JSON object; empty when missing or being replaced."""
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _mtime(path: Path) -> float:
    try:
        return path.stat().st_mtime
    except OSError:
        return 0.0


def _subdirs(folder: Path) -> list[Path]:
    try:
        return [p for p in folder.iterdir() if p.is_dir()]
    except OSError:
        return []


def _tree_size(folder: Path) -> int:
    total = 0
    for base, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                continue
    return total


def _flatten(config: dict[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, dict) and value:
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = json.dumps(value, default=str)
    return flat


__all__ = ["MetricsLog", "Run", "RunStore", "Series", "in_overview", "section_of"]
