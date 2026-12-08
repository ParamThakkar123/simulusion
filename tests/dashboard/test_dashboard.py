"""The dashboard's reader and HTTP server, on run directories written by hand."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any, Iterator

import pytest

from simulusion.dashboard.runs import (
    MetricsLog,
    RunStore,
    Series,
    in_overview,
    section_of,
)
from simulusion.dashboard.server import DashboardServer


def _write_run(path: Path, rows: list[dict], **status: Any) -> Path:
    path.mkdir(parents=True)
    (path / "metrics.jsonl").write_text("".join(json.dumps(r) + "\n" for r in rows))
    if status:
        (path / "status.json").write_text(json.dumps(status))
    return path


def _row(step: int, **metrics: float) -> dict:
    return {"step": step, "time": 1000.0 + step, **metrics}


# ----------------------------------------------------------------- metrics


def test_metrics_are_read_incrementally_and_half_lines_wait(tmp_path: Path) -> None:
    path = tmp_path / "metrics.jsonl"
    path.write_text(json.dumps(_row(1, loss=3.0)) + '\n{"step": 2, "lo')
    log = MetricsLog(path)
    log.refresh()
    assert log.series["loss"].steps == [1]
    with path.open("a") as file:
        file.write('ss": 2.0, "time": 5.0}\n')
    log.refresh()
    assert log.series["loss"].values == [3.0, 2.0]
    path.write_text(json.dumps(_row(1, loss=9.0)) + "\n")  # started over
    log.refresh()
    assert log.series["loss"].values == [9.0]


def test_a_resumed_run_replaces_the_steps_it_repeats(tmp_path: Path) -> None:
    rows = [_row(s, loss=float(s)) for s in (1, 2, 3, 4)]
    rows += [_row(3, loss=30.0), _row(3, score=1.0), _row(4, loss=40.0)]
    run = _write_run(tmp_path / "run", rows)
    series = RunStore([run]).runs()[0].metrics()["series"]
    assert series["loss"]["step"] == [1, 2, 3, 4]
    assert series["loss"]["value"] == [1.0, 2.0, 30.0, 40.0]
    assert series["score"]["value"] == [1.0]


def test_sampling_keeps_spikes_and_both_ends() -> None:
    series = Series()
    for i in range(10_000):
        series.append(i, float(i), 100.0 if i == 4321 else 0.0)
    sampled = series.sampled(200)
    assert len(sampled["step"]) <= 202
    assert sampled["step"][0] == 0 and sampled["step"][-1] == 9999
    assert sampled["value"][sampled["step"].index(4321)] == 100.0


def test_non_finite_values_are_reported_not_plotted(tmp_path: Path) -> None:
    rows = [_row(1, loss=1.0), _row(2, loss=float("nan")), _row(3, loss=float("inf"))]
    run = _write_run(tmp_path / "run", rows)
    series = RunStore([run]).runs()[0].metrics()["series"]["loss"]
    assert series["value"] == [1.0, None, None]
    assert series["nonfinite"] == {"count": 2, "first": 2}


@pytest.mark.parametrize(
    ("metric", "section"),
    [
        ("rollout/psnr", "Imagination"),
        ("eval/eval_avg_reward", "Return"),
        ("train/loss/reward_nll", "World model"),
        ("train/loss/kl_raw", "World model"),
        ("train/actor_loss", "Policy"),
        ("train/grad_norm/actor", "Optimisation"),
        ("train/replay/fill_ratio", "Data and speed"),
        ("train/something", "Other"),
    ],
)
def test_metric_sections(metric: str, section: str) -> None:
    assert section_of(metric) == section


def test_overview_leaves_out_details() -> None:
    assert in_overview("train/model_loss")
    assert not in_overview("eval/eval_std_reward")
    assert not in_overview("train/grad_norm/actor_clipped")


# -------------------------------------------------------------------- runs


def test_finds_nested_runs_and_skips_folders_with_nothing_to_show(
    tmp_path: Path,
) -> None:
    _write_run(tmp_path / "a", [_row(1, loss=1.0)])
    _write_run(tmp_path / "group" / "b", [_row(1, loss=1.0)])
    _write_run(tmp_path / "a" / "checkpoints" / "x", [_row(1, loss=1.0)])
    _write_run(tmp_path / "empty", [])
    (tmp_path / "config-only").mkdir()
    (tmp_path / "config-only" / "config.yaml").write_text("a: 1\n")
    store = RunStore([tmp_path, tmp_path / "a"])
    assert sorted(run.name for run in store.runs()) == ["a", "group/b"]


def test_run_states(tmp_path: Path) -> None:
    now = time.time()
    live = dict(progress=5, budget=10, unit="steps", started=now - 5)
    _write_run(tmp_path / "live", [], state="running", updated=now, **live)
    _write_run(tmp_path / "gone", [], state="running", updated=now - 9999, **live)
    _write_run(
        tmp_path / "bad", [], state="failed", updated=now, error="ValueError: x", **live
    )
    old = _write_run(tmp_path / "old", [_row(7, loss=1.0)])
    os.utime(old / "metrics.jsonl", (now - 9999, now - 9999))
    found = {run.name: run.summary() for run in RunStore([tmp_path]).runs()}
    assert {name: s["state"] for name, s in found.items()} == {
        "live": "running",
        "gone": "silent",
        "bad": "failed",
        "old": "ended",
    }
    assert found["bad"]["error"] == "ValueError: x"
    assert found["old"]["progress"] == 7  # no status.json: the last logged step
    assert found["old"]["headline"] == {"metric": "loss", "value": 1.0}


def test_config_logs_and_checkpoints(tmp_path: Path) -> None:
    run = _write_run(tmp_path / "run", [_row(1, loss=1.0)])
    (run / "config.yaml").write_text("task: genie\nmodel:\n  depth: 4\n")
    checkpoint = run / "checkpoints" / "step_00000001"
    checkpoint.mkdir(parents=True)
    (checkpoint / "checkpoint.json").write_text('{"progress": 1, "time": 2.0}')
    (run / "checkpoints" / ".tmp_step_2").mkdir()
    (run / "train.log").write_bytes(b"first line\nsecond line\nthird line\n")
    found = RunStore([run]).runs()[0]
    config = found.config()
    assert config["flat"] == {"task": '"genie"', "model.depth": "4"}
    assert [c["name"] for c in config["checkpoints"]] == ["step_00000001"]
    assert found.logs()["text"].startswith("first line")
    assert found.logs(tail=15)["text"] == "third line\n"  # cut at a line start


# ------------------------------------------------------------------ server


@pytest.fixture
def server(tmp_path: Path) -> Iterator[DashboardServer]:
    run = _write_run(tmp_path / "runs" / "one", [_row(1, loss=float("nan"))])
    rollout = run / "rollouts" / "step_00000001"
    rollout.mkdir(parents=True)
    (rollout / "rollout.json").write_text(json.dumps({"clips": [{}], "step": 1}))
    (rollout / "0_real.png").write_bytes(b"png")
    (tmp_path / "runs" / "secret.png").write_bytes(b"no")
    server = DashboardServer([tmp_path / "runs"], port=0)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    yield server
    server.shutdown()
    server.server_close()


def _get(server: DashboardServer, path: str, **headers: str) -> tuple[int, bytes]:
    url = f"http://127.0.0.1:{server.server_address[1]}/{path}"
    try:
        with urllib.request.urlopen(
            urllib.request.Request(url, headers=headers), timeout=10
        ) as response:
            return response.status, response.read()
    except urllib.error.HTTPError as error:
        return error.code, error.read()


def _strict(body: bytes) -> Any:
    """Parse as a browser does: NaN and Infinity are errors."""

    def refuse(token: str) -> None:
        raise AssertionError(f"{token} is not JSON")

    return json.loads(body, parse_constant=refuse)


def test_server_serves_the_page_and_its_assets(server: DashboardServer) -> None:
    status, page = _get(server, "")
    assert status == 200 and b"app.js" in page
    for asset in (
        "app.js",
        "chart.js",
        "rollouts.js",
        "util.js",
        "style.css",
        "logo.svg",
    ):
        assert _get(server, asset)[0] == 200, asset


def test_server_api(server: DashboardServer) -> None:
    runs = _strict(_get(server, "api/runs")[1])["runs"]
    assert [r["id"] for r in runs] == ["0/one"]
    first = _strict(_get(server, "api/metrics?run=0/one")[1])
    assert first["series"]["loss"]["value"] == [None]
    again = _get(server, f"api/metrics?run=0/one&version={first['version']}")[1]
    assert _strict(again)["unchanged"] is True
    rollouts = _strict(_get(server, "api/rollouts?run=0/one")[1])["rollouts"]
    assert rollouts[0]["dir"] == "step_00000001"
    image = "api/image?run=0/one&dir=step_00000001&file="
    assert _get(server, image + "0_real.png") == (200, b"png")
    for endpoint in ("config", "logs"):
        assert _get(server, f"api/{endpoint}?run=0/one")[0] == 200


@pytest.mark.parametrize(
    "path",
    [
        "../server.py",
        "%2e%2e/server.py",
        "api/metrics?run=0/../..",
        "api/image?run=0/one&dir=step_00000001&file=../../../secret.png",
        "api/image?run=0/one&dir=..&file=0_real.png",
        "api/nope?run=0/one",
    ],
)
def test_server_only_serves_run_files(server: DashboardServer, path: str) -> None:
    assert _get(server, path)[0] == 404


def test_server_refuses_other_hosts_names(server: DashboardServer) -> None:
    assert _get(server, "api/runs", Host="attacker.example")[0] == 403
    assert _get(server, "api/runs", Host="localhost:1234")[0] == 200


def test_dashboard_does_not_import_torch() -> None:
    code = "import sys, simulusion.dashboard; sys.exit('torch' in sys.modules)"
    assert subprocess.run([sys.executable, "-c", code], check=False).returncode == 0


def test_cli_explains_a_missing_runs_folder(tmp_path: Path, monkeypatch) -> None:
    from click.testing import CliRunner

    from simulusion.cli import app

    monkeypatch.chdir(tmp_path)
    result = CliRunner().invoke(app, ["dashboard"])
    assert result.exit_code == 2 and "simulusion dashboard DIR" in result.output
