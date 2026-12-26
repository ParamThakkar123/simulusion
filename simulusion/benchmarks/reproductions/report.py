"""Render the reproduction table as Markdown, plain text or JSON."""

from __future__ import annotations

import json
from collections.abc import Sequence
from typing import Any

from .papers import ALGORITHMS
from .registry import AlgorithmStatus, Comparison, algorithm_statuses, comparisons

__all__ = ["render", "render_json", "render_markdown", "render_text"]

_INTRO = (
    "Each row puts a number from the paper next to Simulusion's own runs. "
    "Statuses are computed from the recorded runs, never set by hand: "
    "*reproduced* needs the paper's protocol, at least its number of seeds and "
    "a mean within tolerance of its score; *partial* means a run matches the "
    "score but with fewer seeds or a deviation from the protocol; *below "
    "paper* means no run comes within tolerance; *not comparable* means the "
    "runs measure something else (one BSuite setting where the paper averages "
    "all of them, or a larger step budget). Tolerance is the paper's "
    "standard deviation where it reports one, otherwise 5% of the gap between "
    "a random policy and the paper's score. A family is *partial* when any of "
    "its results is reproduced or partial, *not reproduced* when it has runs "
    "and none matches, *not run* when it has paper targets and no runs yet, "
    "and *experimental* when no paper result is recorded for it at all."
)


def _score(value: float | None) -> str:
    if value is None:
        return "—"
    return f"{value:.3f}".rstrip("0").rstrip(".") if abs(value) < 10 else f"{value:.1f}"


def _ours(c: Comparison) -> str:
    if not c.runs:
        return "—"
    seeds = len({r.seed for r in c.runs})
    return f"{_score(c.ours)} ({seeds} seed{'s' if seeds != 1 else ''})"


def _paper(c: Comparison) -> str:
    text = _score(c.paper.score)
    if c.paper.std is not None:
        text += f" ± {_score(c.paper.std)}"
    seeds = "seeds not stated" if c.paper.seeds is None else f"{c.paper.seeds} seeds"
    return f"{text} ({seeds})"


def _task(c: Comparison) -> str:
    return f"{c.paper.benchmark} / {c.paper.task}"


def render_markdown(
    statuses: Sequence[AlgorithmStatus] | None = None,
) -> str:
    """The full report: a summary per family, then every compared result."""
    statuses = algorithm_statuses() if statuses is None else statuses
    lines = ["# Reproductions", "", _INTRO, "", "## Summary", ""]
    lines += ["| Model | Status | Results compared | Paper |", "|---|---|---|---|"]
    for s in statuses:
        algo = ALGORITHMS[s.key]
        counted = sum(1 for c in s.comparisons if c.runs)
        compared = f"{counted} of {len(s.comparisons)}" if s.comparisons else "none yet"
        lines.append(
            f"| {algo.name} | {s.status} | {compared} | [{algo.paper}]({algo.url}) |"
        )

    for s in statuses:
        if not s.comparisons:
            continue
        algo = ALGORITHMS[s.key]
        lines += ["", f"## {algo.name}", ""]
        lines += [
            "| Benchmark / task | Metric | Paper | Ours | Status | Why |",
            "|---|---|---|---|---|---|",
        ]
        for c in s.comparisons:
            lines.append(
                f"| {_task(c)} | {c.paper.metric} | {_paper(c)} | {_ours(c)} "
                f"| {c.status} | {'; '.join(c.reasons)} |"
            )
        lines += ["", "### Sources, deviations and runs", ""]
        for c in s.comparisons:
            lines.append(f"- **{_task(c)}**: paper number from {c.paper.source}.")
            if c.paper.note:
                lines.append(f"  {c.paper.note}")
            if c.deviations:
                lines.append("  Deviations: " + "; ".join(c.deviations) + ".")
            for r in c.runs:
                where = (
                    f"commit `{r.git_commit[:8]}`" if r.git_commit else "commit unknown"
                )
                bits = [f"seed {r.seed}: {_score(r.score)}", where]
                if r.date:
                    bits.append(r.date)
                if r.hardware:
                    bits.append(r.hardware)
                lines.append("  Run " + ", ".join(bits) + ".")
                if r.notes:
                    lines.append(f"  {r.notes}")
    return "\n".join(lines) + "\n"


def render_text(statuses: Sequence[AlgorithmStatus] | None = None) -> str:
    """A compact terminal table: one line per family, then per result."""
    statuses = algorithm_statuses() if statuses is None else statuses
    width = max(len(ALGORITHMS[s.key].name) for s in statuses)
    lines = []
    for s in statuses:
        lines.append(f"{ALGORITHMS[s.key].name:<{width}}  {s.status}")
        for c in s.comparisons:
            lines.append(
                f"  {_task(c):<32} paper {_paper(c):<22} ours {_ours(c):<18} {c.status}"
            )
    return "\n".join(lines) + "\n"


def _comparison_json(c: Comparison) -> dict[str, Any]:
    return {
        "benchmark": c.paper.benchmark,
        "task": c.paper.task,
        "metric": c.paper.metric,
        "paper": {
            "score": c.paper.score,
            "std": c.paper.std,
            "seeds": c.paper.seeds,
            "source": c.paper.source,
            "tolerance": c.paper.tolerance,
        },
        "ours": c.ours,
        "status": c.status,
        "reasons": list(c.reasons),
        "deviations": list(c.deviations),
        "runs": [r.to_json() for r in c.runs],
    }


def render_json(statuses: Sequence[AlgorithmStatus] | None = None) -> str:
    """Everything, machine-readable."""
    statuses = algorithm_statuses() if statuses is None else statuses
    data = [
        {
            "algorithm": s.key,
            "name": ALGORITHMS[s.key].name,
            "paper": ALGORITHMS[s.key].url,
            "status": s.status,
            "results": [_comparison_json(c) for c in s.comparisons],
        }
        for s in statuses
    ]
    return json.dumps(data, indent=2) + "\n"


def render(fmt: str = "text", algorithm: str | None = None) -> str:
    """The report in ``fmt`` (``text``, ``markdown`` or ``json``)."""
    statuses = algorithm_statuses(comparisons())
    if algorithm is not None:
        if algorithm not in ALGORITHMS:
            raise KeyError(
                f"unknown algorithm {algorithm!r}; choose from {sorted(ALGORITHMS)}"
            )
        statuses = [s for s in statuses if s.key == algorithm]
    renderers = {"text": render_text, "markdown": render_markdown, "json": render_json}
    if fmt not in renderers:
        raise ValueError(f"unknown format {fmt!r}; choose from {sorted(renderers)}")
    return renderers[fmt](statuses)
