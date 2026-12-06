"""The reproduction table: status rules, recorded runs and the CLI."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import replace
from pathlib import Path

import pytest
from click.testing import CliRunner

from simulusion import cli
from simulusion.benchmarks.reproductions import (
    ALGORITHMS,
    PAPER_RESULTS,
    PaperResult,
    RunResult,
    algorithm_statuses,
    compare,
    comparisons,
    load_results,
    paper_protocol,
    render,
    result_from_run_dir,
    save_result,
)
from simulusion.configs.dreamer_v3_benchmarks import BENCHMARKS

PAPER = PaperResult(
    "dreamer-v3",
    "dmc-proprio",
    "walker-walk",
    "return",
    score=900,
    seeds=5,
    source="test",
)
BSUITE = PaperResult(
    "dreamer-v3",
    "bsuite",
    "catch",
    "bsuite_score",
    score=0.9,
    seeds=10,
    source="test",
)


def run(
    score: float, seed: int = 1, paper: PaperResult = PAPER, **changes
) -> RunResult:
    settings = dict(paper_protocol(paper.algorithm, paper.benchmark))
    if paper.benchmark == "bsuite":
        settings["env_steps"] = 50_000
    deviations = changes.pop("known_deviations", ())
    settings.update(changes)
    return RunResult(
        paper.algorithm,
        paper.benchmark,
        paper.task,
        paper.metric,
        score=score,
        seed=seed,
        settings=settings,
        known_deviations=tuple(deviations),
    )


# --- status rules -----------------------------------------------------------


def test_no_run_is_not_run() -> None:
    assert compare(PAPER, []).status == "not run"


def test_enough_clean_seeds_within_tolerance_reproduce() -> None:
    # Tolerance is 5% of the gap to a random policy (0): 45 below 900.
    runs = [run(860 + seed, seed=seed) for seed in range(5)]
    result = compare(PAPER, runs)
    assert result.status == "reproduced"
    assert result.ours == pytest.approx(862)


def test_one_matching_seed_is_only_partial() -> None:
    result = compare(PAPER, [run(910)])
    assert result.status == "partial"
    assert "1 of the paper's 5 seeds" in result.reasons


def test_a_protocol_deviation_caps_the_status_at_partial() -> None:
    runs = [run(950, seed=s, model_size="25m") for s in range(5)]
    result = compare(PAPER, runs)
    assert result.status == "partial"
    assert "model_size 25m (paper: 12m)" in result.deviations


def test_a_known_deviation_also_caps_the_status() -> None:
    runs = [run(950, seed=s, known_deviations=["resumed"]) for s in range(5)]
    assert compare(PAPER, runs).status == "partial"


def test_missing_setting_counts_as_a_deviation() -> None:
    result = run(950)
    settings = dict(result.settings)
    del settings["replay_ratio"]
    deviations = replace(result, settings=settings).deviations(PAPER.protocol())
    assert deviations == ["replay_ratio not recorded (paper: 512)"]


def test_no_run_within_tolerance_is_below_paper() -> None:
    result = compare(PAPER, [run(800), run(850, seed=2)])
    assert result.status == "below paper"
    assert result.reasons == ("best run 850, needs 855",)


def test_one_bsuite_setting_is_not_comparable_to_the_paper_mean() -> None:
    good = run(1.0, paper=BSUITE, bsuite_settings="catch/0")
    result = compare(BSUITE, [good])
    assert result.status == "not comparable"
    assert result.ours == 1.0


def test_a_longer_budget_than_the_paper_is_not_comparable() -> None:
    result = compare(PAPER, [run(999, env_steps=1_000_000)])
    assert result.status == "not comparable"
    assert "trained 1M steps, the paper 500K" in result.reasons


def test_a_shorter_budget_stays_comparable() -> None:
    assert compare(PAPER, [run(999, env_steps=100_000)]).status == "partial"


def test_unknown_paper_seed_count_never_reproduces() -> None:
    paper = replace(PAPER, seeds=None)
    result = compare(paper, [run(900 + s, seed=s) for s in range(10)])
    assert result.status == "partial"
    assert "the paper does not state its seed count" in result.reasons


def test_tolerance_prefers_the_papers_spread() -> None:
    assert replace(PAPER, std=30.0).tolerance == 30.0
    assert replace(PAPER, random=100.0).tolerance == pytest.approx(40.0)


def test_family_status_follows_its_results() -> None:
    reproduced = compare(PAPER, [run(900, seed=s) for s in range(5)])
    below = compare(replace(PAPER, task="cheetah-run"), [run(1)])
    by_key = {s.key: s for s in algorithm_statuses([reproduced])}
    assert by_key["dreamer-v3"].status == "reproduced"
    assert by_key["iris"].status == "experimental"
    mixed = {s.key: s for s in algorithm_statuses([reproduced, below])}
    assert mixed["dreamer-v3"].status == "partial"
    only_below = {s.key: s for s in algorithm_statuses([below])}
    assert only_below["dreamer-v3"].status == "experimental"


# --- paper data -------------------------------------------------------------


def test_paper_protocol_comes_from_the_training_presets() -> None:
    spec = BENCHMARKS["atari100k"]
    assert paper_protocol("dreamer-v3", "atari100k") == {
        "env_steps": spec.env_steps,
        "action_repeat": spec.action_repeat,
        "env_instances": spec.env_instances,
        **dict(spec.config),
    }
    assert paper_protocol("dreamer-v3", "bsuite")["bsuite_settings"] == "all"
    with pytest.raises(KeyError):
        paper_protocol("iris", "atari100k")


def test_paper_results_are_unique_and_cite_a_table() -> None:
    keys = [p.key for p in PAPER_RESULTS]
    assert len(keys) == len(set(keys))
    for paper in PAPER_RESULTS:
        assert paper.algorithm in ALGORITHMS
        assert "Table" in paper.source
        paper.protocol()  # every benchmark has a preset


# --- recorded runs ----------------------------------------------------------


def test_every_recorded_run_has_a_paper_result_and_a_commit() -> None:
    runs = load_results()
    assert runs, "the recorded results did not load"
    table = comparisons(runs)  # raises on a run with no paper result
    assert sum(len(c.runs) for c in table) == len(runs)
    for result in runs:
        assert len(result.git_commit) == 40
        assert result.date


def test_recorded_dreamer_v3_statuses() -> None:
    # Pins the shipped table, so a changed rule or result shows up in review.
    statuses = {(c.paper.benchmark, c.paper.task): c.status for c in comparisons()}
    assert statuses[("dmc-proprio", "cartpole-swingup")] == "partial"
    assert statuses[("atari100k", "boxing")] == "partial"
    assert statuses[("dmc-visual", "cartpole-swingup")] == "below paper"
    assert statuses[("bsuite", "memory_len")] == "not comparable"


def test_save_and_load_round_trip(tmp_path: Path) -> None:
    result = run(901, known_deviations=["a note"])
    path = save_result(result, root=tmp_path)
    assert path.parent.name == "dreamer-v3"
    assert load_results(tmp_path) == [result]
    save_result(replace(result, score=902), root=tmp_path)  # same seed: replaced
    assert [r.score for r in load_results(tmp_path)] == [902]


def test_save_refuses_an_unknown_algorithm(tmp_path: Path) -> None:
    with pytest.raises(KeyError):
        save_result(replace(run(1), algorithm="nope"), root=tmp_path)


def _write_run(tmp_path: Path, last_step: int, *, dirty: bool = False) -> Path:
    run_dir = tmp_path / "run"
    (run_dir / "resume_100").mkdir(parents=True)
    (run_dir / "run.json").write_text(
        json.dumps(
            {
                "command": ["demo.py", "train"],
                "gpus": ["Test GPU"],
                "git": {"commit": "a" * 40, "dirty": dirty},
            }
        )
    )
    (run_dir / "run_config.yaml").write_text(
        "trainer:\n  seed: 3\nmodel:\n  env: walker-walk\n  action_repeat: 2\n"
        "  total_steps: 500\n  model_size: 12m\n  seed: 99\n  replay_ratio: 512\n"
    )
    (run_dir / "segments.json").write_text(
        json.dumps([{"dir": ".", "offset": 0}, {"dir": "resume_100", "offset": 100}])
    )
    (run_dir / "metrics.jsonl").write_text(
        json.dumps({"eval_avg_reward": 10.0, "step": 100}) + "\n"
    )
    (run_dir / "resume_100" / "metrics.jsonl").write_text(
        json.dumps({"train_avg_reward": 5.0, "step": 50})
        + "\n"
        + json.dumps({"eval_avg_reward": 812.25, "step": last_step})
        + "\n"
    )
    return run_dir


def test_result_from_run_dir_reads_the_final_evaluation(tmp_path: Path) -> None:
    result = result_from_run_dir(
        _write_run(tmp_path, last_step=400, dirty=True),
        algorithm="dreamer-v3",
        benchmark="dmc-proprio",
        task="walker-walk",
        date="2026-12-03",
    )
    assert result.score == 812.25
    assert result.seed == 3  # the first seed in the config, the trainer's
    assert result.settings == {
        "env_steps": 500,
        "action_repeat": 2,
        "env_instances": 1,
        "replay_ratio": 512,
        "model_size": "12m",
    }
    assert result.hardware == "Test GPU"
    assert result.known_deviations == (
        "trained from a working tree with uncommitted changes",
    )


def test_result_from_run_dir_refuses_an_unfinished_run(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="finished runs only"):
        result_from_run_dir(
            _write_run(tmp_path, last_step=200),
            algorithm="dreamer-v3",
            benchmark="dmc-proprio",
            task="walker-walk",
        )


# --- rendering and CLI ------------------------------------------------------


def test_render_formats() -> None:
    markdown = render("markdown")
    assert "| DreamerV3 | partial |" in markdown
    assert "arXiv:2301.04104v2, Table 9" in markdown
    data = json.loads(render("json", "dreamer-v3"))
    assert [entry["algorithm"] for entry in data] == ["dreamer-v3"]
    assert "IRIS" in render("text")
    with pytest.raises(ValueError):
        render("html")


def test_cli_prints_the_table() -> None:
    result = CliRunner().invoke(cli.app, ["reproductions", "--algorithm", "dreamer-v3"])
    assert result.exit_code == 0, result.output
    assert "atari100k / boxing" in result.output


def test_cli_rejects_an_unknown_algorithm() -> None:
    result = CliRunner().invoke(cli.app, ["reproductions", "--algorithm", "nope"])
    assert result.exit_code != 0
    assert "unknown algorithm" in result.output


def test_cli_writes_utf8_when_redirected() -> None:
    # A locale encoding like Windows' cp1252 must not leak into a saved report.
    env = {**os.environ, "PYTHONIOENCODING": "cp1252"}
    out = subprocess.run(
        [
            sys.executable,
            "-m",
            "simulusion.cli",
            "reproductions",
            "--format",
            "markdown",
        ],
        capture_output=True,
        env=env,
        check=True,
    ).stdout
    assert "11.7 ± 1.9".encode() in out


def test_lewm_protocol_comes_from_the_code_defaults():
    from simulusion.benchmarks.reproductions import paper_protocol

    p = paper_protocol("leworldmodel", "pusht")
    # App. D/E/F.1: batch 128, 10 epochs, 224 px, frameskip 5, history 3;
    # CEM 300/30/30 iterations on Push-T, horizon 5; goals 25 ahead, budget 50.
    assert (p["batch_size"], p["epochs"], p["img_size"]) == (128, 10, 224)
    assert (p["frameskip"], p["history_size"], p["sigreg_weight"]) == (5, 3, 0.1)
    assert (p["cem_samples"], p["cem_elites"], p["cem_iterations"]) == (300, 30, 30)
    assert (p["horizon"], p["goal_offset"], p["budget"], p["trials"]) == (5, 25, 50, 50)
    two_room = paper_protocol("leworldmodel", "two_room")
    assert two_room["history_size"] == 1 and two_room["cem_iterations"] == 10
    with pytest.raises(KeyError):
        paper_protocol("leworldmodel", "atari100k")
