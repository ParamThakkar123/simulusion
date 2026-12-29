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
    cheetah = replace(PAPER, task="cheetah-run")
    below = compare(cheetah, [run(1, paper=cheetah)])
    by_key = {s.key: s for s in algorithm_statuses([reproduced])}
    assert by_key["dreamer-v3"].status == "reproduced"
    assert by_key["iris"].status == "experimental"
    mixed = {s.key: s for s in algorithm_statuses([reproduced, below])}
    assert mixed["dreamer-v3"].status == "partial"
    only_below = {s.key: s for s in algorithm_statuses([below])}
    assert only_below["dreamer-v3"].status == "not reproduced"
    unrun = compare(replace(PAPER, task="cheetah-run"), [])
    only_unrun = {s.key: s for s in algorithm_statuses([unrun])}
    assert only_unrun["dreamer-v3"].status == "not run"


def test_every_family_with_a_paper_target_starts_as_not_run() -> None:
    statuses = {s.key: s.status for s in algorithm_statuses()}
    for key in ("planet", "iris", "diamond", "leworldmodel"):
        assert statuses[key] == "not run", key
    for key in ("genie", "dit", "jepa"):  # no paper result recorded
        assert statuses[key] == "experimental", key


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
        paper_protocol("genie", "atari100k")
    with pytest.raises(KeyError):
        paper_protocol("iris", "dmc-proprio")


def test_iris_protocol_follows_the_paper() -> None:
    # IRIS Tables 5-6 (600 epochs, 500 collecting, 200 steps each, horizon 20),
    # Table 3 (16 tokens), Sec. 3.2 (100 final episodes), frameskip 4.
    assert paper_protocol("iris", "atari100k") == {
        "env_steps": 400_000,
        "action_repeat": 4,
        "repeat_action_probability": 0.0,
        "total_epochs": 600,
        "collection_epochs": 500,
        "env_steps_per_epoch": 200,
        "tokens_per_frame": 16,
        "imagination_horizon": 20,
        "eval_episodes": 100,
    }


def test_diamond_protocol_follows_the_paper() -> None:
    # DIAMOND Table 3: 1000 epochs of 100 env steps and 400 training steps,
    # batch 32, 3 Euler steps, horizon 15, frameskip 4, 30 no-ops, life loss.
    assert paper_protocol("diamond", "atari100k") == {
        "env_steps": 400_000,
        "frameskip": 4,
        "model_preset": "none",
        "num_epochs": 1000,
        "environment_steps_per_epoch": 100,
        "training_steps_per_epoch": 400,
        "batch_size": 32,
        "num_sampling_steps": 3,
        "imagination_horizon": 15,
        "max_noop": 30,
        "terminate_on_life_loss": True,
    }


def test_planet_protocol_is_the_papers_appendix() -> None:
    cartpole = paper_protocol("planet", "dmc-visual", "cartpole-swingup")
    assert cartpole["action_repeats"] == 8
    assert paper_protocol("planet", "dmc-visual", "walker-walk")["action_repeats"] == 2
    assert (cartpole["planning_horizon"], cartpole["num_candidates"]) == (12, 1000)
    assert (cartpole["batch_size"], cartpole["chunk_length"]) == (50, 50)
    assert cartpole["env_steps"] == 1_000_000
    with pytest.raises(KeyError):
        paper_protocol("planet", "dmc-visual", "hopper-hop")
    with pytest.raises(KeyError):
        paper_protocol("planet", "dmc-proprio", "cartpole-swingup")


def test_planet_defaults_still_differ_from_the_paper() -> None:
    # The protocol is written out because the defaults are not the paper's;
    # when they are fixed, read the protocol from them as for IRIS.
    from simulusion.training.tasks.planet import PlanetConfig

    paper = paper_protocol("planet", "dmc-visual", "cartpole-swingup")
    defaults = PlanetConfig()
    assert defaults.planning_horizon != paper["planning_horizon"]
    assert defaults.batch_size != paper["batch_size"]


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
    statuses = {
        (c.paper.benchmark, c.paper.task): c.status
        for c in comparisons()
        if c.paper.algorithm == "dreamer-v3"
    }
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


def _write_epoch_run(
    tmp_path: Path, model: str, metric: str, *, epochs: int, last: int
) -> Path:
    """A run directory laid out as the shared Trainer writes IRIS and DIAMOND."""
    run_dir = tmp_path / "run"
    run_dir.mkdir()
    (run_dir / "run.json").write_text(
        json.dumps({"command": ["train"], "git": {"commit": "b" * 40}})
    )
    (run_dir / "run_config.yaml").write_text(
        f"task: x\ntrainer:\n  max_steps: {epochs}\n  seed: 4\nmodel:\n{model}"
        "eval_episodes: null\n"
    )
    (run_dir / "train_metrics.jsonl").write_text(
        json.dumps({"loss": 1.0, "step": last})
        + "\n"
        + json.dumps({metric: 71.5, "step": last})
        + "\n"
        + json.dumps({"rollout/psnr": 20.0, "step": last})
        + "\n"
    )
    return run_dir


IRIS_MODEL = (
    "  total_epochs: 600\n  collection_epochs: 500\n  env_steps_per_epoch: 200\n"
    "  max_env_steps: 100000\n  action_repeat: 4\n"
    "  repeat_action_probability: 0.0\n  tokens_per_frame: 16\n"
    "  imagination_horizon: 20\n  eval_episodes: 100\n"
)
DIAMOND_MODEL = (
    "  preset: null\n  frameskip: 4\n  num_epochs: 1000\n"
    "  environment_steps_per_epoch: 100\n  training_steps_per_epoch: 400\n"
    "  batch_size: 32\n  num_sampling_steps: 3\n  imagination_horizon: 15\n"
    "  max_noop: 30\n  terminate_on_life_loss: true\n"
)


def test_an_iris_run_on_the_papers_protocol_has_no_deviation(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=600
    )
    result = result_from_run_dir(
        run_dir, algorithm="iris", benchmark="atari100k", task="boxing"
    )
    assert (result.score, result.seed, result.eval_episodes) == (71.5, 4, 100)
    assert result.deviations(paper_protocol("iris", "atari100k")) == []


def test_an_iris_run_records_the_epochs_it_was_given(tmp_path: Path) -> None:
    # train(total_epochs=100) overrides the config's 600: the trainer's budget
    # is what ran, and fewer collection epochs mean fewer frames.
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=100, last=100
    )
    settings = result_from_run_dir(
        run_dir, algorithm="iris", benchmark="atari100k", task="boxing"
    ).settings
    assert settings["total_epochs"] == 100
    assert settings["env_steps"] == 100 * 200 * 4


def test_a_diamond_run_on_the_papers_protocol_has_no_deviation(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, DIAMOND_MODEL, "eval/eval_reward", epochs=1000, last=1000
    )
    result = result_from_run_dir(
        run_dir, algorithm="diamond", benchmark="atari100k", task="boxing"
    )
    assert result.score == 71.5
    assert result.deviations(paper_protocol("diamond", "atari100k")) == []


def test_a_smaller_diamond_preset_is_a_deviation(tmp_path: Path) -> None:
    model = DIAMOND_MODEL.replace("preset: null", "preset: small")
    run_dir = _write_epoch_run(
        tmp_path, model, "eval/eval_reward", epochs=1000, last=1000
    )
    result = result_from_run_dir(
        run_dir, algorithm="diamond", benchmark="atari100k", task="boxing"
    )
    assert result.deviations(paper_protocol("diamond", "atari100k")) == [
        "model_preset small (paper: none)"
    ]


def test_an_unfinished_epoch_run_is_refused(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=300
    )
    with pytest.raises(ValueError, match="finished runs only"):
        result_from_run_dir(
            run_dir, algorithm="iris", benchmark="atari100k", task="boxing"
        )


@pytest.mark.parametrize(
    ("algorithm", "reason"),
    [("planet", "PlanetConfig defaults"), ("leworldmodel", "goal-reaching")],
)
def test_families_whose_runs_cannot_be_read_say_why(
    tmp_path: Path, algorithm: str, reason: str
) -> None:
    with pytest.raises(ValueError, match=reason):
        result_from_run_dir(tmp_path, algorithm=algorithm, benchmark="b", task="t")


def test_every_shipped_result_file_is_well_formed() -> None:
    # A contributed JSON must load as a RunResult, sit in its algorithm's
    # folder under the name save_result gives it, and keep every setting its
    # protocol names (a missing one would read as a deviation by accident).
    from simulusion.benchmarks.reproductions import RESULTS_DIR

    files = sorted(RESULTS_DIR.glob("*/*.json"))
    assert files
    for path in files:
        result = RunResult.from_json(json.loads(path.read_text(encoding="utf-8")))
        assert path.parent.name == result.algorithm, path
        # The name save_result gives it.
        assert path.name == f"{result.benchmark}__{result.task}__seed{result.seed}.json"
        paper = next(p for p in PAPER_RESULTS if p.key == result.key)
        assert set(paper.protocol()) <= set(result.settings), path


def _submit(*args: str):
    return CliRunner().invoke(cli.app, ["reproductions", "submit", *args])


def test_cli_submit_writes_the_result_and_shows_its_status(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=600
    )
    out = tmp_path / "results"
    args = [str(run_dir), "--algorithm", "iris", "--benchmark", "atari100k"]
    args += ["--task", "boxing", "--date", "2026-12-26", "--results-dir", str(out)]
    result = _submit(*args)
    assert result.exit_code == 0, result.output
    assert "status with 1 recorded seed(s): partial (1 of the paper's 5 seeds)" in (
        result.output
    )
    saved = json.loads((out / "iris" / "atari100k__boxing__seed4.json").read_text())
    assert saved["score"] == 71.5 and saved["date"] == "2026-12-26"


def test_cli_submit_dry_run_writes_nothing(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=600
    )
    out = tmp_path / "results"
    result = _submit(
        str(run_dir), "--algorithm", "iris", "--benchmark", "atari100k",
        "--task", "boxing", "--results-dir", str(out), "--dry-run",
    )  # fmt: skip
    assert result.exit_code == 0, result.output
    assert "wrote" not in result.output and not out.exists()


def test_cli_submit_refuses_an_unfinished_run(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=10
    )
    result = _submit(
        str(run_dir), "--algorithm", "iris", "--benchmark", "atari100k",
        "--task", "boxing", "--results-dir", str(tmp_path / "r"),
    )  # fmt: skip
    assert result.exit_code != 0
    assert "finished runs only" in result.output


def test_cli_submit_refuses_a_task_with_no_paper_result(tmp_path: Path) -> None:
    run_dir = _write_epoch_run(
        tmp_path, IRIS_MODEL, "eval/eval_mean_return", epochs=600, last=600
    )
    result = _submit(
        str(run_dir), "--algorithm", "iris", "--benchmark", "atari100k",
        "--task", "alien", "--dry-run",
    )  # fmt: skip
    assert result.exit_code != 0
    assert "no paper result" in result.output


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
