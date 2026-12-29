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

A model family is

``reproduced``
    when every paper result recorded for it is;
``partial``
    when at least one is reproduced or partial;
``not reproduced``
    when runs exist and none matches its paper result (all below paper or
    not comparable);
``not run``
    when it has paper results and no run of any of them;
``experimental``
    when no paper result is recorded for it at all, so nothing can be checked.
"""

from __future__ import annotations

import json
import re
import statistics
from collections.abc import Callable, Iterable, Mapping, Sequence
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
#: Family statuses besides reproduced, partial, not run and experimental.
NOT_REPRODUCED = "not reproduced"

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


def _read_run_config(path: Path) -> dict[str, Any]:
    """A resolved ``run_config.yaml``: ``task``, ``trainer``, ``model``, ...."""
    import yaml

    data = yaml.safe_load(path.read_text(encoding="utf-8"))
    if not isinstance(data, dict):
        raise ValueError(f"{path} is not a run config")
    return data


@dataclass(frozen=True)
class _Reading:
    """What one family's run directory says about the run.

    Attributes:
        settings: The protocol settings, keyed as the family's protocol.
        budget: The progress the run was asked for, in the unit its metrics
            count (environment frames for Dreamer, epochs for IRIS/DIAMOND).
        metrics: The metrics file holding the evaluations.
        score_key: The evaluation's mean-return metric in that file.
        eval_episodes: Episodes each evaluation averages, if recorded.
    """

    settings: dict[str, Any]
    budget: int
    metrics: str
    score_key: str
    eval_episodes: int | None = None


def _read_dreamer_v3(config: Mapping[str, Any], benchmark: str) -> _Reading:
    # The agent steps one environment, so env_instances is 1.
    model = config["model"]
    settings: dict[str, Any] = {
        "env_steps": int(model["total_steps"]),
        "action_repeat": int(model["action_repeat"]),
        "env_instances": 1,
        "replay_ratio": int(model["replay_ratio"]),
        "model_size": str(model["model_size"]),
    }
    if benchmark == "bsuite":
        settings["bsuite_settings"] = model["env"]
    return _Reading(settings, settings["env_steps"], "metrics.jsonl", "eval_avg_reward")


def _epochs(config: Mapping[str, Any], configured: Any) -> int:
    """Epochs the run was asked for: the trainer's budget, else the config's."""
    budget = config.get("trainer", {}).get("max_steps")
    return int(budget if budget is not None else configured)


def _eval_episodes(config: Mapping[str, Any], default: Any) -> int | None:
    value = config.get("eval_episodes")
    value = default if value is None else value
    return None if value is None else int(value)


def _read_iris(config: Mapping[str, Any], benchmark: str) -> _Reading:
    model = config["model"]
    epochs = _epochs(config, model["total_epochs"])
    collected = min(epochs, int(model["collection_epochs"])) * int(
        model["env_steps_per_epoch"]
    )
    episodes = _eval_episodes(config, model.get("eval_episodes"))
    settings = {
        "env_steps": min(collected, int(model["max_env_steps"]))
        * int(model["action_repeat"]),
        "action_repeat": int(model["action_repeat"]),
        "repeat_action_probability": float(model["repeat_action_probability"]),
        "total_epochs": epochs,
        "collection_epochs": int(model["collection_epochs"]),
        "env_steps_per_epoch": int(model["env_steps_per_epoch"]),
        "tokens_per_frame": int(model["tokens_per_frame"]),
        "imagination_horizon": int(model["imagination_horizon"]),
        "eval_episodes": episodes,
    }
    return _Reading(
        settings, epochs, "train_metrics.jsonl", "eval/eval_mean_return", episodes
    )


def _read_diamond(config: Mapping[str, Any], benchmark: str) -> _Reading:
    model = config["model"]
    epochs = _epochs(config, model["num_epochs"])
    settings = {
        "env_steps": epochs
        * int(model["environment_steps_per_epoch"])
        * int(model["frameskip"]),
        "frameskip": int(model["frameskip"]),
        "model_preset": model.get("preset") or "none",
        "num_epochs": epochs,
        "environment_steps_per_epoch": int(model["environment_steps_per_epoch"]),
        "training_steps_per_epoch": int(model["training_steps_per_epoch"]),
        "batch_size": int(model["batch_size"]),
        "num_sampling_steps": int(model["num_sampling_steps"]),
        "imagination_horizon": int(model["imagination_horizon"]),
        "max_noop": int(model["max_noop"]),
        "terminate_on_life_loss": bool(model["terminate_on_life_loss"]),
    }
    return _Reading(
        settings,
        epochs,
        "train_metrics.jsonl",
        "eval/eval_reward",
        _eval_episodes(config, None),
    )


#: How to read each family's run directory, by algorithm key.
_READERS: dict[str, Callable[[Mapping[str, Any], str], _Reading]] = {
    "dreamer-v3": _read_dreamer_v3,
    "iris": _read_iris,
    "diamond": _read_diamond,
}

#: Families whose run directories cannot be read yet, and why.
_UNREADABLE = {
    "planet": (
        "Planet.train writes PlanetConfig defaults to run_config.yaml, not the "
        "model and planner it trained, so the file cannot show the protocol"
    ),
    "leworldmodel": (
        "LeWM is scored by goal-reaching planning after training, not in its "
        "run directory; build the RunResult from that evaluation"
    ),
}


def _final_eval(run_dir: Path, metrics: str, key: str) -> tuple[float, int]:
    """The last evaluation of a run: ``(mean return, progress)``.

    Follows ``segments.json`` when a run was resumed into subdirectories, whose
    metrics count progress from the resume point.
    """
    segments: list[dict[str, Any]] = [{"dir": ".", "offset": 0}]
    if (run_dir / "segments.json").exists():
        segments = json.loads((run_dir / "segments.json").read_text())
    last: tuple[float, int] | None = None
    for segment in segments:
        path = run_dir / segment["dir"] / metrics
        if not path.exists():
            continue
        for line in path.read_text(encoding="utf-8").splitlines():
            record = json.loads(line) if line.strip() else {}
            if key in record:
                step = int(record.get("step", 0)) + int(segment["offset"])
                last = (float(record[key]), step)
    if last is None:
        raise ValueError(f"{run_dir} has no {key!r} evaluation in its {metrics}")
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
    as BSuite's is) the final evaluation from the family's metrics file. A run
    whose final evaluation is short of its budget is refused: it did not
    finish. Works for DreamerV3, IRIS and DIAMOND.

    Raises:
        KeyError: ``algorithm`` is unknown.
        ValueError: The family's runs cannot be read (PlaNet, LeWM: the error
            says why), or the run did not finish.
    """
    if algorithm not in ALGORITHMS:
        raise KeyError(f"unknown algorithm {algorithm!r}")
    if algorithm in _UNREADABLE:
        raise ValueError(f"cannot record a {algorithm} run: {_UNREADABLE[algorithm]}")
    if algorithm not in _READERS:
        raise ValueError(f"{algorithm} has no paper result to record a run against")
    run_dir = Path(run_dir)
    meta = json.loads((run_dir / "run.json").read_text(encoding="utf-8"))
    config = _read_run_config(run_dir / "run_config.yaml")
    reading = _READERS[algorithm](config, benchmark)
    if score is None:
        score, step = _final_eval(run_dir, reading.metrics, reading.score_key)
        if step < reading.budget:
            raise ValueError(
                f"{run_dir}: last evaluation at {step} of {reading.budget}; "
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
        seed=int(config["trainer"]["seed"]),
        settings=reading.settings,
        known_deviations=tuple(deviations),
        eval_episodes=eval_episodes
        if eval_episodes is not None
        else reading.eval_episodes,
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
        if not rows:
            status = EXPERIMENTAL
        elif statuses == {REPRODUCED}:
            status = REPRODUCED
        elif statuses & {REPRODUCED, PARTIAL}:
            status = PARTIAL
        elif statuses == {NOT_RUN}:
            status = NOT_RUN
        else:
            status = NOT_REPRODUCED
        out.append(AlgorithmStatus(key, status, rows))
    return out
