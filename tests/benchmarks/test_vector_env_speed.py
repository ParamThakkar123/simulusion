"""The vectorized-environment speed benchmark (issue #99)."""

import json
import sys

import numpy as np
import pytest
import torch

from simulusion.benchmarks import vector_env_speed as speed


class Env:
    """Ends after ``length`` steps; counts how often it is reset."""

    def __init__(self, length=3):
        self.length, self.t, self.resets = length, 0, 0
        self.action_space = self

    def sample(self):
        return np.array([1.0, -1.0], dtype=np.float32)

    def reset(self):
        self.t, self.resets = 0, self.resets + 1
        return {"image": np.zeros((3, 4, 4), dtype=np.uint8)}

    def step(self, action):
        assert self.t < self.length, "stepped a finished episode"
        self.t += 1
        obs = {"image": np.zeros((3, 4, 4), dtype=np.uint8)}
        return obs, 0.0, self.t == self.length, {}

    def close(self):
        pass


class VecEnv:
    """Two envs in one process, ending after 2 and 4 steps."""

    total_envs = 2
    action_space = Env()

    def __init__(self):
        self.t, self.resets = 0, 0

    def reset_batch(self):
        self.t, self.resets = 0, self.resets + 1

    def step_batch(self, actions):
        assert actions.shape == (2, 2)
        self.t += 1
        return {"done": torch.tensor([self.t >= 2, self.t >= 4])}


def test_single_env_resets_finished_episodes():
    env = Env(length=3)
    count, seconds = speed.time_single_env(env, steps=7)
    assert count == 7
    assert seconds > 0
    assert env.resets == 3


def test_steps_of_finished_envs_are_not_counted():
    vec_env = VecEnv()
    # Env 0 takes 2 real steps, idles until env 1 finishes at 4, then both reset.
    count, _ = speed.time_vector_env(vec_env, steps=5)
    assert count == 2 + 4 + 2
    assert vec_env.resets == 2


def test_report_gives_speedup_over_the_single_env():
    single = speed.SpeedResult("single env", 1, 100, 2.0)
    fast = speed.SpeedResult("vectorized", 4, 400, 4.0)
    assert (single.steps_per_second, fast.steps_per_second) == (50.0, 100.0)

    table = speed.format_table([single, fast])
    assert "2.00x" in table.splitlines()[-1]


@pytest.mark.skipif(sys.platform == "win32", reason="Spawning workers is slow.")
def test_cartpole_end_to_end(tmp_path, capsys):
    pytest.importorskip("pygame", reason="rendering CartPole needs pygame")
    out = tmp_path / "speed.json"
    speed.main(
        ["--env", "CartPole-v1", "--num-envs", "1", "2", "--steps", "5"]
        + ["--out", str(out)]
    )
    assert "steps/s" in capsys.readouterr().out
    rows = json.loads(out.read_text())["results"]
    assert [row["num_envs"] for row in rows] == [1, 1, 2]
    assert all(row["steps_per_second"] > 0 for row in rows)
