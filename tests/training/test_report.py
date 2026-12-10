"""Reporting runs to a Simulusion Platform: what is sent, in what order, and
that a run sent again (or resumed) only adds what is new."""

from __future__ import annotations

import json
import math
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Iterator

import pytest
from click.testing import CliRunner

from simulusion.cli import app
from simulusion.training.report import (
    STATE_NAME,
    PlatformError,
    PlatformReport,
    sync_run,
)
from tests.training.test_rollouts import _fit, _Task

TOKEN = "spt_test"


class FakePlatform:
    """The platform's /v0/training-runs routes, as far as reports go."""

    def __init__(self) -> None:
        self.runs: dict[str, dict[str, Any]] = {}  # by key
        self.calls: list[tuple[str, str]] = []
        self.refuse = False
        platform = self

        class Handler(BaseHTTPRequestHandler):
            def log_message(self, format: str, *args: Any) -> None:
                pass

            def do_PUT(self) -> None:
                platform.handle(self, "PUT")

            def do_POST(self) -> None:
                platform.handle(self, "POST")

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_address[1]}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()

    def by_id(self, run_id: str) -> dict[str, Any]:
        return next(r for r in self.runs.values() if r["id"] == run_id)

    def handle(self, request: BaseHTTPRequestHandler, method: str) -> None:
        length = int(request.headers.get("Content-Length") or 0)
        data = request.rfile.read(length)
        path = request.path
        self.calls.append((method, path))
        if self.refuse or request.headers.get("Authorization") != f"Bearer {TOKEN}":
            return self.reply(request, 401, {"detail": "no"})
        parts = path.strip("/").split("/")[2:]  # after v0/training-runs
        if parts[0] == "by-key":
            run = self.runs.setdefault(
                parts[1],
                {
                    "id": f"tr{len(self.runs)}",
                    "lines": [],
                    "sheets": {},
                    "rollouts": {},
                },
            )
            run["open"] = json.loads(data)
            return self.reply(
                request,
                200,
                {
                    "id": run["id"],
                    "lines": len(run["lines"]),
                    "url": f"/training-run/?id={run['id']}",
                },
            )
        run = self.by_id(parts[0])
        kind = parts[1]
        if kind == "metrics":
            body = json.loads(data)
            have = len(run["lines"])
            if body["start"] <= have:
                run["lines"].extend(body["lines"][have - body["start"] :])
            return self.reply(request, 200, {"next": len(run["lines"])})
        if kind == "status":
            run["status"] = json.loads(data)
        elif kind == "log":
            run["log"] = json.loads(data)
        elif kind == "rollouts" and len(parts) == 5:
            run["sheets"][(int(parts[2]), parts[4])] = data
        elif kind == "rollouts":
            record = json.loads(data)
            for clip in record["clips"]:
                for side in ("real", "model"):
                    if (int(parts[2]), clip[side]) not in run["sheets"]:
                        return self.reply(request, 400, {"detail": "sheet first"})
            run["rollouts"][int(parts[2])] = record
        self.reply(request, 204, None)

    @staticmethod
    def reply(request: BaseHTTPRequestHandler, code: int, body: Any) -> None:
        payload = json.dumps(body).encode() if body is not None else b""
        request.send_response(code)
        request.send_header("Content-Length", str(len(payload)))
        request.end_headers()
        request.wfile.write(payload)


@pytest.fixture
def platform(monkeypatch: pytest.MonkeyPatch) -> Iterator[FakePlatform]:
    fake = FakePlatform()
    monkeypatch.setenv("PLATFORM_URL", fake.url)
    monkeypatch.setenv("PLATFORM_TOKEN", TOKEN)
    yield fake
    fake.server.shutdown()


def _run_dir(tmp_path: Path) -> Path:
    run = tmp_path / "run"
    run.mkdir()
    (run / "config.yaml").write_text("trainer:\n  seed: 3\ntask: toy\n")
    (run / "run.json").write_text(json.dumps({"task": "toy", "progress_unit": "steps"}))
    (run / "metrics.jsonl").write_bytes(
        b'{"step": 1, "train/loss": 2.0}\n\n{"step": 2, "train/loss": 1.0}\n{"step": 3, "tr'
    )
    (run / "status.json").write_text(json.dumps({"state": "running", "progress": 2}))
    (run / "train.log").write_bytes(b"first\nsecond\n")
    return run


def test_a_sync_sends_everything_once(tmp_path: Path, platform: FakePlatform) -> None:
    run = _run_dir(tmp_path)
    report = sync_run(run)
    sent = next(iter(platform.runs.values()))
    assert report.page == f"{platform.url}/training-run/?id={sent['id']}"
    assert sent["open"]["task"] == "toy" and sent["open"]["unit"] == "steps"
    assert sent["open"]["config_flat"] == {"trainer.seed": "3", "task": '"toy"'}
    # The half-written last line waits; the blank one is skipped.
    assert [json.loads(x)["step"] for x in sent["lines"]] == [1, 2]
    assert sent["status"]["status"]["state"] == "running"
    assert sent["log"] == {"text": "first\nsecond\n", "size": len("first\nsecond\n")}
    assert platform.calls[-1][1].endswith("/status")  # last

    # The line is finished, and the run is sent again: only the new line goes.
    with (run / "metrics.jsonl").open("ab") as file:
        file.write(b'ain/loss": 0.5}\n')
    calls = len(platform.calls)
    sync_run(run)
    assert [json.loads(x)["step"] for x in sent["lines"]] == [1, 2, 3]
    new = [c for c in platform.calls[calls:] if c[0] == "POST"]
    assert len(new) == 1
    assert len(platform.runs) == 1  # the key is kept in the run directory
    assert json.loads((run / STATE_NAME).read_text())["key"] in platform.runs


def test_a_platform_that_lost_lines_gets_them_again(
    tmp_path: Path, platform: FakePlatform
) -> None:
    run = _run_dir(tmp_path)
    report = PlatformReport(run, platform.url, TOKEN)
    report.sync()
    sent = next(iter(platform.runs.values()))
    del sent["lines"][1:]  # the platform has only the first
    (run / "metrics.jsonl").write_text(
        '{"step": 1, "train/loss": 2.0}\n{"step": 2, "train/loss": 1.0}\n'
        '{"step": 3, "train/loss": 0.5}\n'
    )
    report.sync()
    assert [json.loads(x)["step"] for x in sent["lines"]] == [1, 2, 3]


def test_rollouts_go_sheets_first_and_without_nan(
    tmp_path: Path, platform: FakePlatform
) -> None:
    run = _run_dir(tmp_path)
    folder = run / "rollouts" / "step_00000500"
    folder.mkdir(parents=True)
    for name in ("0_real.png", "0_model.png"):
        (folder / name).write_bytes(b"\x89PNG\r\n\x1a\n" + name.encode())
    record = {
        "context": 5,
        "horizon": 2,
        "clips": [
            {"real": "0_real.png", "model": "0_model.png", "psnr": [math.inf, 30.0]}
        ],
    }
    (folder / "rollout.json").write_text(json.dumps(record))
    # One still being written is left for later.
    (run / "rollouts" / ".tmp_step_00000600").mkdir()
    sync_run(run)
    sent = next(iter(platform.runs.values()))
    assert sent["rollouts"][500]["clips"][0]["psnr"] == [None, 30.0]
    assert sent["sheets"][(500, "0_real.png")].endswith(b"0_real.png")


def test_without_a_platform_sync_says_what_to_set(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.delenv("PLATFORM_URL", raising=False)
    monkeypatch.delenv("PLATFORM_TOKEN", raising=False)
    with pytest.raises(PlatformError, match="PLATFORM_URL"):
        sync_run(_run_dir(tmp_path))


def test_the_cli_reports_refusals(tmp_path: Path, platform: FakePlatform) -> None:
    run = _run_dir(tmp_path)
    ok = CliRunner().invoke(app, ["sync", str(run)])
    assert ok.exit_code == 0, ok.output
    assert "/training-run/?id=" in ok.output
    platform.refuse = True
    refused = CliRunner().invoke(app, ["sync", str(run)])
    assert refused.exit_code == 1 and "401" in refused.output


def test_a_training_run_reports_as_it_trains(
    tmp_path: Path, platform: FakePlatform
) -> None:
    run = _fit(tmp_path, _Task({}), eval_every=2, rollout_horizon=4)
    sent = next(iter(platform.runs.values()))
    assert sent["status"]["status"]["state"] == "finished"
    assert sent["status"]["checkpoints"][-1]["progress"] == 4
    lines = [json.loads(x) for x in sent["lines"]]
    local = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert lines == local
    assert sorted(sent["rollouts"]) == [2, 4]


def test_training_goes_on_when_the_platform_is_down(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv("PLATFORM_URL", "http://127.0.0.1:9")  # nothing listens
    monkeypatch.setenv("PLATFORM_TOKEN", TOKEN)
    run = _fit(tmp_path, _Task({}))
    assert json.loads((run / "status.json").read_text())["state"] == "finished"
    assert "Could not report this run" in caplog.text


def test_report_false_never_reports(tmp_path: Path, platform: FakePlatform) -> None:
    _fit(tmp_path, _Task({}), report=False)
    assert platform.calls == []
