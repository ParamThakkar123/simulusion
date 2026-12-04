"""Stored runs and the rules that turn them into a reproduction status.

A status is never set by hand. It is computed from the runs saved under
``results/`` and the paper numbers in :mod:`.papers`:

``reproduced``
    At least as many seeds as the paper, every one following the paper's
    protocol with no known deviation, and their mean within the tolerance
    of the paper's score.
``partial``
    Some run matches the paper's score, but with fewer seeds or a
    deviation from its protocol (both are listed).
``below paper``
    Runs exist, and none comes within the tolerance of the paper's score.
``not comparable``
    Every run measures something other than the paper's number: a subset of
    what the paper's score averages over (one BSuite setting of many), or a
    larger step budget than the paper allows. Its score is shown but neither
    matches nor misses the paper.
``not run``
    No run of this task has been recorded.

A model family is ``reproduced`` when every result recorded for it is,
``partial`` when at least one is reproduced or partial, and ``experimental``
otherwise, including when nothing has been run.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

from .papers import ALGORITHMS, PAPER_RESULTS, PaperResult

__all__ = [
    "RESULTS_DIR",
    "AlgorithmStatus",
    "Comparison",
    "RunResult",
    "algorithm_statuses",
    "compare",
    "comparisons",
    "load_results",
    "result_from_run_dir",
    "save_result",
]

#: Where the recorded runs live, one JSON file per run under ``<algorithm>/``.
RESULTS_DIR = Path(__file__).parent / "results"

REPRODUCED = "reproduced"
PARTIAL = "partial"
BELOW = "below paper"
INCOMPARABLE = "not comparable"
NOT_RUN = "not run"
EXPERIMENTAL = "experimental"

#: Protocol settings that change what the score measures when they differ,
#: rather than only how hard it was to reach.
_SCOPE_SETTINGS = ("bsuite_settings",)


@dataclass(frozen=True)
class RunResult:
    """One training run's final score and how it was produced.

    Attributes:
        algorithm, benchmark, task, metric: Which :class:`PaperResult` the run
            is compared with.
        score: The final end-of-training evaluation (never the best periodic
            one, which would be the maximum of a noisy quantity).
        seed: The run's seed.
        settings: The protocol settings the run used, with the keys of
            :func:`~.papers.paper_protocol`. A key the run left out counts as
            a deviation.
        known_deviations: Departures from the paper the settings cannot show,
            in words (a code version since fixed, a crash and resume).
        eval_episodes: Episodes the final evaluation averaged over.
        git_commit: Commit the run was trained at.
        date: Day training finished, ``YYYY-MM-DD``.
        hardware: GPU or machine it ran on.
        command: The command that trained it.
        notes: Anything else worth keeping.
    """

    algorithm: str
    benchmark: str
    task: str
    metric: str
    score: float
    seed: int
    settings: Mapping[str, Any]
    known_deviations: tuple[str, ...] = ()
    eval_episodes: int | None = None
    git_commit: str = ""
    date: str = ""
    hardware: str = ""
    command: str = ""
    notes: str = ""

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.algorithm, self.benchmark, self.task, self.metric)

    def deviations(self, protocol: Mapping[str, Any]) -> list[str]:
        """Every way this run departs from ``protocol``, in words."""
        found = []
        for name, expected in protocol.items():
            if expected is None:
                continue  # the protocol leaves it open (BSuite's step budget)
            actual = self.settings.get(name)
            if actual != expected:
                shown = "not recorded" if actual is None else _fmt(actual)
                found.append(f"{name} {shown} (paper: {_fmt(expected)})")
        found.extend(self.known_deviations)
        return found

    def incomparable(self, protocol: Mapping[str, Any]) -> list[str]:
        """Why this run's score does not measure the paper's number, if it doesn't.

        A different scope (one BSuite setting where the paper averages all of
        them) measures another quantity; a larger step budget than the paper's
        could beat it unfairly. A smaller budget, model or replay ratio only
        makes the paper's score harder to reach, so it stays comparable.
        """
        reasons = []
        for name in _SCOPE_SETTINGS:
            if name in protocol and self.settings.get(name) != protocol[name]:
                reasons.append(
                    f"scores {name} {_fmt(self.settings.get(name))}, "
                    f"the paper {_fmt(protocol[name])}"
                )
        budget, ours = protocol.get("env_steps"), self.settings.get("env_steps")
        if budget is not None and ours is not None and ours > budget:
            reasons.append(f"trained {_fmt(ours)} steps, the paper {_fmt(budget)}")
        return reasons

    def to_json(self) -> dict[str, Any]:
        data = asdict(self)
        data["settings"] = dict(self.settings)
        data["known_deviations"] = list(self.known_deviations)
        return data

    @classmethod
    def from_json(cls, data: Mapping[str, Any]) -> RunResult:
        fields = dict(data)
        fields["settings"] = dict(fields.get("settings", {}))
        fields["known_deviations"] = tuple(fields.get("known_deviations", ()))
        return cls(**fields)


def _fmt(value: Any) -> str:
    if isinstance(value, int) and not isinstance(value, bool) and value >= 10_000:
        return f"{value // 1000}K" if value < 1_000_000 else f"{value / 1e6:g}M"
    return str(value)


def _file_name(result: RunResult) -> str:
    task = re.sub(r"[^A-Za-z0-9_.-]+", "_", result.task)
    return f"{result.benchmark}__{task}__seed{result.seed}.json"


def save_result(result: RunResult, root: Path | None = None) -> Path:
    """Write ``result`` under ``root`` (default :data:`RESULTS_DIR`).

    A run of the same algorithm, benchmark, task and seed is replaced.
    """
    if result.algorithm not in ALGORITHMS:
        raise KeyError(f"unknown algorithm {result.algorithm!r}")
    folder = (RESULTS_DIR if root is None else Path(root)) / result.algorithm
    folder.mkdir(parents=True, exist_ok=True)
    path = folder / _file_name(result)
    path.write_text(json.dumps(result.to_json(), indent=2) + "\n", encoding="utf-8")
    return path


def load_results(root: Path | None = None) -> list[RunResult]:
    """Every run recorded under ``root`` (default :data:`RESULTS_DIR`)."""
    base = RESULTS_DIR if root is None else Path(root)
    return [
        RunResult.from_json(json.loads(path.read_text(encoding="utf-8")))
        for path in sorted(base.glob("*/*.json"))
    ]


def _yaml_scalars(path: Path) -> dict[str, str]:
    """``key: value`` pairs of a resolved run config, first occurrence wins."""
    values: dict[str, str] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        match = re.match(r"\s+(\w+):\s*(.*?)\s*$", line)
        if match and match.group(1) not in values:
            values[match.group(1)] = match.group(2)
    return values


def _final_eval(run_dir: Path) -> tuple[float, int]:
    """The last evaluation of a run: ``(mean return, env step)``.

    Follows ``segments.json`` when a run was resumed into subdirectories, whose
    metrics count steps from the resume point.
    """
    segments: list[dict[str, Any]] = [{"dir": ".", "offset": 0}]
    if (run_dir / "segments.json").exists():
        segments = json.loads((run_dir / "segments.json").read_text())
    last: tuple[float, int] | None = None
    for segment in segments:
        metrics = run_dir / segment["dir"] / "metrics.jsonl"
        if not metrics.exists():
            continue
        for line in metrics.read_text(encoding="utf-8").splitlines():
            record = json.loads(line) if line.strip() else {}
            if "eval_avg_reward" in record:
                step = int(record.get("step", 0)) + int(segment["offset"])
                last = (float(record["eval_avg_reward"]), step)
    if last is None:
        raise ValueError(f"{run_dir} has no evaluation in its metrics")
    return last


def result_from_run_dir(
    run_dir: str | Path,
    *,
    algorithm: str,
    benchmark: str,
    task: str,
    metric: str = "return",
    score: float | None = None,
    known_deviations: Sequence[str] = (),
    eval_episodes: int | None = None,
    date: str = "",
    notes: str = "",
) -> RunResult:
    """A :class:`RunResult` from a run directory the trainer wrote.

    Reads the seed, protocol settings and budget from ``run_config.yaml``, the
    commit, GPU and command from ``run.json``, and (unless ``score`` is given,
    as BSuite's is) the final evaluation from ``metrics.jsonl``. A run whose
    final evaluation is short of its step budget is refused: it did not
    finish.

    The agent steps one environment, so ``env_instances`` is recorded as 1.
    """
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    config = _yaml_scalars(run_dir / "run_config.yaml")
    budget = int(config["total_steps"])
    settings: dict[str, Any] = {
        "env_steps": budget,
        "action_repeat": int(config["action_repeat"]),
        "env_instances": 1,
        "replay_ratio": int(config["replay_ratio"]),
        "model_size": config["model_size"],
    }
    if benchmark == "bsuite":
        settings["bsuite_settings"] = config["env"]
    if score is None:
        score, step = _final_eval(run_dir)
        if step < budget:
            raise ValueError(
                f"{run_dir}: last evaluation at step {step} of {budget}; "
                "record finished runs only"
            )
    git = meta.get("git", {})
    deviations = list(known_deviations)
    if git.get("dirty"):
        deviations.append("trained from a working tree with uncommitted changes")
    return RunResult(
        algorithm=algorithm,
        benchmark=benchmark,
        task=task,
        metric=metric,
        score=round(float(score), 3),
        seed=int(config["seed"]),
        settings=settings,
        known_deviations=tuple(deviations),
        eval_episodes=eval_episodes,
        git_commit=str(git.get("commit", "")),
        date=date,
        hardware=", ".join(meta.get("gpus", [])) or str(meta.get("device", "")),
        command=" ".join(meta.get("command", [])),
        notes=notes,
    )


@dataclass(frozen=True)
class Comparison:
    """A paper result next to the runs recorded for it, and the verdict."""

    paper: PaperResult
    runs: tuple[RunResult, ...]
    status: str
    reasons: tuple[str, ...]
    ours: float | None = None
    deviations: tuple[str, ...] = field(default=())


def compare(paper: PaperResult, runs: Iterable[RunResult]) -> Comparison:
    """Apply the status rules of this module to one paper result."""
    runs = tuple(sorted((r for r in runs if r.key == paper.key), key=lambda r: r.seed))
    if not runs:
        return Comparison(paper, runs, NOT_RUN, ("no run recorded",))
    protocol = paper.protocol()
    target = paper.score - paper.tolerance
    deviations = {id(r): r.deviations(protocol) for r in runs}
    all_deviations = tuple(dict.fromkeys(d for r in runs for d in deviations[id(r)]))
    ours = statistics.fmean(r.score for r in runs)

    comparable = [r for r in runs if not r.incomparable(protocol)]
    if not comparable:
        why = tuple(dict.fromkeys(w for r in runs for w in r.incomparable(protocol)))
        return Comparison(paper, runs, INCOMPARABLE, why, ours, all_deviations)
    ours = statistics.fmean(r.score for r in comparable)

    clean = [r for r in comparable if not deviations[id(r)]]
    if clean:
        clean_mean = statistics.fmean(r.score for r in clean)
        seeds = len({r.seed for r in clean})
        if clean_mean >= target and paper.seeds is not None and seeds >= paper.seeds:
            return Comparison(
                paper,
                runs,
                REPRODUCED,
                (f"{seeds} seeds on the paper's protocol",),
                clean_mean,
            )

    if not any(r.score >= target for r in comparable):
        best = max(r.score for r in comparable)
        return Comparison(
            paper,
            runs,
            BELOW,
            (f"best run {best:g}, needs {target:g}",),
            ours,
            all_deviations,
        )
    reasons = []
    seeds = len({r.seed for r in comparable})
    if paper.seeds is None:
        reasons.append("the paper does not state its seed count")
    elif seeds < paper.seeds:
        reasons.append(f"{seeds} of the paper's {paper.seeds} seeds")
    if all_deviations:
        reasons.append("deviates from the paper's protocol")
    return Comparison(paper, runs, PARTIAL, tuple(reasons), ours, all_deviations)


def comparisons(
    results: Iterable[RunResult] | None = None,
    papers: Iterable[PaperResult] = PAPER_RESULTS,
) -> list[Comparison]:
    """A :class:`Comparison` for every paper result, in table order."""
    runs = load_results() if results is None else list(results)
    known = {p.key for p in papers}
    orphans = sorted({r.key for r in runs} - known)
    if orphans:
        raise ValueError(f"runs with no paper result to compare against: {orphans}")
    return [compare(paper, runs) for paper in papers]


@dataclass(frozen=True)
class AlgorithmStatus:
    """A model family's overall status and the comparisons behind it."""

    key: str
    status: str
    comparisons: tuple[Comparison, ...]


def algorithm_statuses(
    table: Sequence[Comparison] | None = None,
) -> list[AlgorithmStatus]:
    """The overall status of every family in :data:`~.papers.ALGORITHMS`."""
    table = comparisons() if table is None else table
    out = []
    for key in ALGORITHMS:
        rows = tuple(c for c in table if c.paper.algorithm == key)
        statuses = {c.status for c in rows}
        if rows and statuses == {REPRODUCED}:
            status = REPRODUCED
        elif statuses & {REPRODUCED, PARTIAL}:
            status = PARTIAL
        else:
            status = EXPERIMENTAL
        out.append(AlgorithmStatus(key, status, rows))
    return out
