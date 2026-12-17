"""Recording imagined rollouts, and the status and log files next to them."""

from __future__ import annotations

import json
from dataclasses import replace
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pytest
import torch
import torch.nn as nn

from simulusion.training.rollouts import recent_windows, record_rollout
from simulusion.training.task import TrainingTask, register_task
from simulusion.training.trainer import Trainer, TrainerConfig
from simulusion.world_model.protocol import (
    ActionSpec,
    State,
    Transition,
    WorldModelBase,
    WorldModelSpec,
)


class _Brightness(WorldModelBase):
    """A world where the action is added to the brightness of a flat image."""

    family = "toy"

    def __init__(self, module: nn.Module, kind: str = "continuous") -> None:
        self.module = module.eval()
        self.device = torch.device("cpu")
        self.spec = WorldModelSpec(
            "toy", (3, 8, 8), ActionSpec(kind, 1 if kind == "continuous" else 3)
        )  # type: ignore[arg-type]

    def _encode(self, frames: torch.Tensor, actions: Optional[torch.Tensor]) -> State:
        return {"level": frames[:, -1].mean((1, 2, 3))}

    def _step(self, state: State, action: torch.Tensor) -> Transition:
        torch.rand(1)  # a sampling model uses the global RNG
        change = action.float().reshape(-1)
        if self.spec.action.kind == "discrete":
            change = change / 100.0
        return Transition({"level": state["level"] + change}, reward=change)

    def _decode(self, state: State) -> torch.Tensor:
        return state["level"].reshape(-1, 1, 1, 1).expand(-1, 3, 8, 8)

    def _save_weights(self, directory: Path) -> dict[str, str]:
        return {}

    @classmethod
    def _load_weights(cls, *args: Any) -> Any:
        raise NotImplementedError


def _clips(count: int = 2, length: int = 12) -> dict[str, Any]:
    actions = torch.full((count, length - 1, 1), 0.02)
    levels = 0.2 + torch.cat([torch.zeros(count, 1), actions[..., 0].cumsum(1)], 1)
    frames = levels.reshape(count, length, 1, 1, 1).expand(-1, -1, 3, 8, 8)
    return {
        "frames": frames,
        "actions": actions,
        "rewards": actions[..., 0],
        "source": "validation",
    }


def test_a_correct_model_scores_high_and_beats_the_copy(tmp_path: Path) -> None:
    metrics = record_rollout(
        _Brightness(nn.Linear(1, 1)), _clips(), tmp_path, 40, horizon=5
    )
    assert metrics["psnr"] > 60 > metrics["psnr_copy"]
    assert metrics["reward_mae"] < 1e-5
    folder = tmp_path / "rollouts" / "step_00000040"
    record = json.loads((folder / "rollout.json").read_text())
    assert (record["context"], record["horizon"]) == (5, 5)
    assert len(record["psnr"]) == len(record["psnr_copy"]) == 5
    # Repeating a frame gets worse the longer the clip keeps changing.
    assert record["psnr_copy"] == sorted(record["psnr_copy"], reverse=True)
    clip = record["clips"][0]
    assert len(clip["actions"]) == len(clip["reward_real"]) == 9
    assert len(clip["reward_model"]) == 5

    from PIL import Image

    assert Image.open(folder / clip["real"]).size == (8 * 10, 8)
    assert Image.open(folder / clip["model"]).size == (8 * 5, 8)


def test_one_hot_actions_become_indices(tmp_path: Path) -> None:
    clips = _clips()
    indices = torch.full((2, 11), 2)
    clips["actions"] = nn.functional.one_hot(indices, 3).float()
    model = _Brightness(nn.Linear(1, 1), "discrete")
    assert record_rollout(model, clips, tmp_path, 1)["psnr"] > 60


def test_actions_outside_the_models_range_are_counted(tmp_path: Path) -> None:
    model = _Brightness(nn.Linear(1, 1))
    model.spec = replace(
        model.spec, action=ActionSpec("continuous", 1, low=-0.01, high=0.01)
    )
    record_rollout(model, _clips(), tmp_path, 1)
    path = tmp_path / "rollouts" / "step_00000001" / "rollout.json"
    assert json.loads(path.read_text())["actions_clipped"] == 1.0


def test_clips_too_short_to_imagine_are_an_error(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="nothing to imagine"):
        record_rollout(_Brightness(nn.Linear(1, 1)), _clips(length=1), tmp_path, 1)


def test_recent_windows_stay_inside_episodes() -> None:
    ends = np.zeros(20)
    ends[[6, 12]] = 1  # episodes are rows 0-6, 7-12 and 13-...
    windows = recent_windows(ends, position=17, full=False, count=9, length=4)
    assert windows[:, 0].tolist() == [13, 9, 3]
    for window in windows:
        assert not ends[window[:-1]].any()
    assert not len(recent_windows(ends, 3, False, 2, 4))  # too little data


def test_recent_windows_follow_the_ring() -> None:
    windows = recent_windows(np.zeros(10), position=3, full=True, count=2, length=4)
    # Oldest row is 3, newest is 2.
    assert windows.tolist() == [[9, 0, 1, 2], [5, 6, 7, 8]]


# ----------------------------------------------------------------- trainer


@register_task("toy-rollout-test")
class _Task(TrainingTask):
    config_cls = dict
    default_max_steps = 4
    clips: Any = staticmethod(lambda count, length: _clips(count, length))

    def setup(self, trainer: Trainer) -> None:
        self.net = nn.Linear(1, 1)
        self.draws: list[float] = []
        self.modes: list[bool] = []
        self.net.train()

    def train_step(self) -> dict:
        self.modes.append(self.net.training)
        self.draws.append(float(torch.rand(1)) + float(np.random.rand()))
        return {"loss": 1.0}

    def rollout_clips(self, count: int, length: int) -> Any:
        return type(self).clips(count, length)

    def world_model(self) -> Any:
        return _Brightness(self.net)


def _fit(tmp_path: Path, task: TrainingTask, **kw: Any) -> Path:
    config = TrainerConfig(
        device="cpu",
        out_dir=str(tmp_path),
        run_name="run",
        log_every=1,
        console=False,
        export_world_model=False,
        **kw,
    )
    trainer = Trainer(config, run_config={})
    return trainer.fit(task).run_dir


def test_trainer_records_at_each_evaluation_and_at_the_end(tmp_path: Path) -> None:
    run = _fit(tmp_path, _Task({}), eval_every=2, rollout_horizon=6)
    names = sorted(p.name for p in (run / "rollouts").iterdir())
    assert names == ["step_00000002", "step_00000004"]
    rows = [json.loads(x) for x in (run / "metrics.jsonl").read_text().splitlines()]
    assert [r["step"] for r in rows if "rollout/psnr" in r] == [2, 4]


def test_recording_does_not_change_training(tmp_path: Path) -> None:
    plain, recorded = _Task({}), _Task({})
    _fit(tmp_path / "a", plain, eval_every=1, rollout_clips=0)
    _fit(tmp_path / "b", recorded, eval_every=1)
    assert (tmp_path / "b" / "run" / "rollouts").is_dir()
    assert not (tmp_path / "a" / "run" / "rollouts").exists()
    assert plain.draws == recorded.draws
    assert all(recorded.modes)  # the recording put the network in eval mode


def test_a_failed_recording_does_not_end_the_run(tmp_path: Path, caplog) -> None:
    class Broken(_Task):
        calls = 0

        def rollout_clips(self, count: int, length: int) -> Any:
            type(self).calls += 1
            raise RuntimeError("no clips today")

    with caplog.at_level("WARNING"):
        run = _fit(tmp_path, Broken({}), eval_every=1)
    assert "no clips today" in caplog.text
    assert Broken.calls == 1  # and is not tried again
    assert json.loads((run / "status.json").read_text())["state"] == "finished"


def test_shorter_episodes_get_shorter_clips(tmp_path: Path) -> None:
    class Short(_Task):
        def rollout_clips(self, count: int, length: int) -> Any:
            return _clips(count, length) if length <= 10 else None

    run = _fit(tmp_path, Short({}), rollout_horizon=30)
    record = next((run / "rollouts").glob("*/rollout.json"))
    assert json.loads(record.read_text())["horizon"] == 4


def test_status_of_finished_failed_and_interrupted_runs(tmp_path: Path) -> None:
    run = _fit(tmp_path / "ok", _Task({}))
    status = json.loads((run / "status.json").read_text())
    assert (status["state"], status["progress"], status["budget"]) == ("finished", 4, 4)

    for error, state in (
        (ValueError("bad batch"), "failed"),
        (KeyboardInterrupt(), "interrupted"),
    ):

        class Stops(_Task):
            def train_step(self) -> dict:
                raise error

        with pytest.raises(type(error)):
            _fit(tmp_path / state, Stops({}))
        status = json.loads((tmp_path / state / "run" / "status.json").read_text())
        assert status["state"] == state
        if state == "failed":
            assert status["error"] == "ValueError: bad batch"
            assert "train_step" in status["traceback"]


def test_log_file_is_written_and_released(tmp_path: Path) -> None:
    import logging

    package = logging.getLogger("simulusion")
    before, level = list(package.handlers), package.level
    package.setLevel("INFO")
    try:
        run = _fit(tmp_path, _Task({}))
    finally:
        package.setLevel(level)
    assert "Training 'toy-rollout-test'" in (run / "train.log").read_text()
    assert package.handlers == before
