"""Headless DIAMOND evaluation in the real environment (issue #184)."""

import re

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")
from gymnasium.spaces import Discrete

from simulusion.configs.diamond_config import DiamondConfig
from simulusion.inference import infer_diamond
from simulusion.training.train_diamond import DiamondAgent

SIZE = 16


class Env:
    """Episode ``k`` lasts ``k`` steps and pays 2.5 per step."""

    action_space = Discrete(4)

    def __init__(self):
        self.episode = 0
        self.t = 0
        self.actions = []
        self.closed = False

    def _obs(self):
        return np.full((SIZE, SIZE, 3), 10 * self.t, dtype=np.uint8)

    def reset(self):
        self.episode += 1
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        self.actions.append(int(action))
        done = self.t == self.episode
        info = {"terminated": done, "truncated": False}
        return self._obs(), 2.5, done, info

    def close(self):
        self.closed = True


def tiny_config():
    return DiamondConfig(
        game="Pong-v5",
        obs_size=SIZE,
        device="cpu",
        diffusion_channels=[32, 32],
        diffusion_res_blocks=1,
        diffusion_cond_dim=16,
        reward_channels=[32, 32],
        reward_res_blocks=1,
        reward_cond_dim=16,
        reward_lstm_dim=16,
        actor_channels=[32, 32],
        actor_lstm_dim=16,
    )


@pytest.fixture
def checkpoint(tmp_path):
    torch.manual_seed(0)
    path = tmp_path / "tiny.pt"
    DiamondAgent(tiny_config(), env=Env()).save_checkpoint(path)
    return str(path)


@pytest.fixture
def envs(monkeypatch):
    """Every environment ``infer_diamond`` builds, with the arguments it used."""
    made = []

    def make(**kwargs):
        env = Env()
        env.kwargs = kwargs
        made.append(env)
        return env

    monkeypatch.setattr(infer_diamond, "make_diamond_atari_env", make)
    return made


def test_agent_reports_each_episode_and_evaluate_their_mean():
    agent = DiamondAgent(tiny_config(), env=Env())
    assert agent.evaluate_episodes(3) == [2.5, 5.0, 7.5]

    agent = DiamondAgent(tiny_config(), env=Env())
    assert agent.evaluate(num_episodes=3) == 5.0


def test_command_prints_each_return_and_the_mean(checkpoint, envs, capsys):
    infer_diamond.main(
        ["--checkpoint", checkpoint, "--game", "Breakout-v5"]
        + ["--episodes", "3", "--seed", "0", "--device", "cpu"]
    )
    out = capsys.readouterr().out
    assert re.findall(r"Episode (\d)/3: return ([\d.]+)", out) == [
        ("1", "2.5"),
        ("2", "5.0"),
        ("3", "7.5"),
    ]
    assert "Mean return: 5.0" in out


def test_env_scores_the_real_game(checkpoint, envs):
    infer_diamond.run_infer(checkpoint, game="Breakout-v5", episodes=1, seed=3)

    [env] = envs
    # Training clips rewards and ends episodes on a lost life; a score does not.
    assert env.kwargs["reward_clip"] is False
    assert env.kwargs["terminate_on_life_loss"] is False
    assert (env.kwargs["game"], env.kwargs["seed"]) == ("Breakout-v5", 3)
    assert env.closed


def test_game_defaults_to_the_checkpoints(checkpoint, envs):
    infer_diamond.run_infer(checkpoint, episodes=1)
    assert envs[0].kwargs["game"] == "Pong-v5"


def test_stochastic_samples_and_the_seed_repeats_it(checkpoint, envs):
    def actions(**kwargs):
        infer_diamond.run_infer(checkpoint, episodes=8, **kwargs)
        return envs[-1].actions

    sampled = actions(deterministic=False, seed=1)
    assert len(set(sampled)) > 1
    assert actions(deterministic=False, seed=1) == sampled
    assert actions(deterministic=False, seed=2) != sampled


def test_policy_flags(monkeypatch):
    calls = []
    monkeypatch.setattr(infer_diamond, "run_infer", lambda **kw: calls.append(kw))
    for flags in ([], ["--stochastic"], ["--deterministic"]):
        infer_diamond.main(["-c", "x.pt", *flags])
    assert [call["deterministic"] for call in calls] == [True, False, True]


def test_record_writes_every_frame(checkpoint, envs, tmp_path):
    cv2 = pytest.importorskip("cv2")
    video = tmp_path / "videos" / "out.mp4"
    infer_diamond.run_infer(checkpoint, episodes=3, record=str(video))

    cap = cv2.VideoCapture(str(video))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    # 1 + 2 + 3 steps and three reset frames.
    assert count == 9


def test_a_game_with_other_actions_is_a_clear_error(checkpoint, monkeypatch):
    class OtherEnv(Env):
        action_space = Discrete(6)

    monkeypatch.setattr(
        infer_diamond, "make_diamond_atari_env", lambda **kwargs: OtherEnv()
    )
    with pytest.raises(ValueError, match="6 actions.*trained with 4"):
        infer_diamond.run_infer(checkpoint, game="Pong-v5", episodes=1)
