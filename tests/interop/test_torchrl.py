"""TorchRL interop: episodes, environments and world models as TorchRL objects."""

from __future__ import annotations

import gymnasium as gym
import numpy as np
import pytest
import torch

pytest.importorskip("torchrl")
pytest.importorskip("tensordict")

from torchrl.envs.utils import check_env_specs  # noqa: E402

from simulusion.data import Episode  # noqa: E402
from simulusion.envs.gym_env import GymImageEnv  # noqa: E402
from simulusion.interop.torchrl import (  # noqa: E402
    DreamTorchRLEnv,
    episode_to_tensordict,
    episodes_to_replay_buffer,
    tensordict_to_episode,
    tensordict_to_episodes,
    to_torchrl_env,
)
from tests.envs.test_dream import LEVEL, _episodes, _Line, _Window  # noqa: E402


def _episode(T: int = 6, *, seed: int = 0, discrete: bool = False) -> Episode:
    rng = np.random.default_rng(seed)
    return Episode(
        frames=rng.integers(0, 255, (T, 8, 10, 3), dtype=np.uint8),
        actions=rng.integers(0, 4, T - 1)
        if discrete
        else rng.normal(size=(T - 1, 2)).astype(np.float32),
        rewards=rng.normal(size=T - 1).astype(np.float32),
        terminated=np.arange(T - 1) == T - 2,
        truncated=np.zeros(T - 1, bool),
        cameras={"wrist": rng.integers(0, 255, (T, 4, 4, 3), dtype=np.uint8)},
        observations={"state": rng.normal(size=(T, 3))},
        language="push",
    )


def _same(a: Episode, b: Episode) -> None:
    np.testing.assert_array_equal(a.frames, b.frames)
    np.testing.assert_array_equal(a.cameras["wrist"], b.cameras["wrist"])
    np.testing.assert_array_equal(a.actions, b.actions)
    np.testing.assert_array_equal(a.rewards, b.rewards)
    np.testing.assert_array_equal(a.terminated, b.terminated)
    np.testing.assert_array_equal(a.truncated, b.truncated)
    np.testing.assert_allclose(
        a.observations["state"], b.observations["state"], rtol=1e-6
    )


def test_an_episode_becomes_transitions_and_comes_back() -> None:
    episode = _episode()
    data = episode_to_tensordict(episode, episode_id=7)
    assert data.batch_size == torch.Size([5])
    assert data["pixels"].shape == (5, 3, 8, 10) and data["pixels"].dtype == torch.uint8
    assert data["pixels_wrist"].shape == (5, 3, 4, 4)
    assert (
        data["action"].dtype == torch.float32 and data["state"].dtype == torch.float32
    )
    assert data["next", "reward"].shape == (5, 1)
    assert data["next", "done"].reshape(-1).tolist() == [False] * 4 + [True]
    assert data["episode"].tolist() == [7] * 5
    # Row t leads from frame t to frame t + 1.
    np.testing.assert_array_equal(
        data["next", "pixels"][2].permute(1, 2, 0).numpy(), episode.frames[3]
    )
    back = tensordict_to_episode(data, language="push")
    _same(episode, back)
    assert back.language == "push"


def test_discrete_actions_and_video_without_actions() -> None:
    data = episode_to_tensordict(_episode(discrete=True))
    assert data["action"].dtype == torch.int64 and data["action"].shape == (5,)
    video = Episode(frames=np.zeros((4, 8, 8, 3), np.uint8))
    data = episode_to_tensordict(video)
    assert "action" not in data.keys() and "reward" not in data["next"].keys()
    assert not data["next", "done"].any()
    back = tensordict_to_episode(data)
    assert back.actions is None and back.rewards is None and len(back) == 4
    with pytest.raises(ValueError, match="two frames"):
        episode_to_tensordict(Episode(frames=np.zeros((1, 8, 8, 3), np.uint8)))


def test_a_batch_of_transitions_splits_into_episodes() -> None:
    episodes = [_episode(6, seed=0), _episode(4, seed=1), _episode(5, seed=2)]
    flat = torch.cat(
        [episode_to_tensordict(e, episode_id=i) for i, e in enumerate(episodes)]
    )
    back = tensordict_to_episodes(flat)
    assert [len(e) for e in back] == [6, 4, 5]
    for original, read in zip(episodes, back):
        _same(original, read)

    # A collector's [B, T] batch: done flags alone mark the ends, and the
    # episode still running when the batch ended is kept.
    row = flat.exclude("episode")[:10]
    batch = torch.stack([row, row])
    back = tensordict_to_episodes(batch)
    assert [len(e) for e in back] == [6, 4, 3] * 2
    assert not back[2].terminated.any()


def test_a_replay_buffer_samples_slices_of_one_episode() -> None:
    episodes = [_episode(9, seed=i) for i in range(4)]
    buffer = episodes_to_replay_buffer(episodes, slice_len=4, batch_size=12)
    assert len(buffer) == 32
    batch = buffer.sample().reshape(3, 4)
    assert batch["pixels"].shape == (3, 4, 3, 8, 10)
    for piece in batch.unbind(0):
        ids = piece["episode"].tolist()
        assert len(set(ids)) == 1  # a slice never crosses episodes
        episode = episodes[ids[0]]
        first = piece["pixels"][0].permute(1, 2, 0).numpy()
        start = next(t for t in range(8) if (episode.frames[t] == first).all())
        np.testing.assert_array_equal(
            piece["action"].numpy(), episode.actions[start : start + 4]
        )
    transitions = episodes_to_replay_buffer(episodes, batch_size=5).sample()
    assert transitions["next", "reward"].shape == (5, 1)
    with pytest.raises(ValueError, match="no transitions"):
        episodes_to_replay_buffer([])


class _Counter(gym.Env):
    """Gymnasium: a grey frame that brightens each step; ends after four."""

    observation_space = gym.spaces.Dict(
        {
            "pixels": gym.spaces.Box(0, 255, (8, 8, 3), np.uint8),
            "agent_pos": gym.spaces.Box(-1, 1, (2,), np.float32),
        }
    )

    def __init__(self, discrete: bool = False) -> None:
        self.action_space = (
            gym.spaces.Discrete(3)
            if discrete
            else gym.spaces.Box(-1.0, 1.0, (2,), np.float32)
        )
        self.t = 0

    def _obs(self):
        return {
            "pixels": np.full((8, 8, 3), 10 * self.t, np.uint8),
            "agent_pos": np.full(2, self.t / 10, np.float32),
        }

    def reset(self, *, seed=None, options=None):
        self.t = 0
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        self.last_action = action
        return self._obs(), float(self.t), False, self.t >= 4, {}


def test_a_library_environment_runs_under_torchrl() -> None:
    env = to_torchrl_env(GymImageEnv(_Counter(), size=(8, 8), include_state=True))
    check_env_specs(env)
    assert env.observation_spec["pixels"].shape == (3, 8, 8)
    assert "state" in env.observation_spec.keys()
    rollout = env.rollout(10)
    assert rollout.batch_size == torch.Size([4])  # cut off by the time limit
    assert rollout["next", "reward"].reshape(-1).tolist() == [1.0, 2.0, 3.0, 4.0]
    assert rollout["next", "truncated"].reshape(-1).tolist() == [False] * 3 + [True]
    assert not rollout["next", "terminated"].any()
    assert rollout["next", "pixels"][:, 0, 0, 0].tolist() == [10, 20, 30, 40]
    # What TorchRL gathered is an episode a world model can train on.
    (episode,) = tensordict_to_episodes(rollout)
    assert len(episode) == 5 and episode.frames[:, 0, 0, 0].tolist() == [
        0,
        10,
        20,
        30,
        40,
    ]
    assert episode.observations["state"].shape == (5, 2)
    assert bool(episode.truncated[-1])

    inner = _Counter(discrete=True)
    discrete = to_torchrl_env(GymImageEnv(inner, size=(8, 8)))
    check_env_specs(discrete)
    assert (
        discrete.action_spec.space.n == 3
        and "state" not in discrete.observation_spec.keys()
    )
    data = discrete.reset()
    discrete.step(data.set("action", torch.tensor(2)))
    assert inner.last_action == 2  # an index in, not a one-hot vector


def test_dreams_are_a_batched_torchrl_environment() -> None:
    env = DreamTorchRLEnv(_Line(), _episodes(), num_envs=4, max_episode_steps=3, seed=0)
    check_env_specs(env)
    assert env.batch_size == torch.Size([4])
    start = env.reset()
    assert (
        start["pixels"].shape == (4, 3, 8, 8) and start["pixels"].dtype == torch.uint8
    )
    position = start["pixels"][:, 0, 0, 0].long() // LEVEL

    start["action"] = torch.full((4,), 2)  # everyone moves right
    out = env.step(start)["next"]
    np.testing.assert_array_equal(out["reward"].reshape(-1).numpy(), position + 1)
    assert (out["pixels"][:, 0, 0, 0].long() == (position + 1) * LEVEL).all()
    assert not out["done"].any()


def test_finished_dreams_restart_alone() -> None:
    env = DreamTorchRLEnv(_Line(), _episodes(), num_envs=4, max_episode_steps=3, seed=0)
    data = env.reset()
    for _ in range(3):
        data["action"] = torch.ones(4, dtype=torch.int64)  # stay
        data = env.step(data)["next"]
    assert data["truncated"].all() and not data["terminated"].any()

    before = data["pixels"].clone()
    env._dreams.clips.sample = lambda rng, count: (  # every restart: position 4
        np.full((count, 6, 8, 8, 3), 4 * LEVEL, np.uint8),
        np.ones((count, 5), np.int64),
        [(0, 0)] * count,
    )
    mask = torch.tensor([True, False, False, True]).reshape(4, 1)
    data = env.reset(data.set("_reset", mask))
    assert data["pixels"][[0, 3], 0, 0, 0].tolist() == [4 * LEVEL] * 2
    assert (data["pixels"][[1, 2]] == before[[1, 2]]).all()
    data["action"] = torch.full((4,), 2)
    out = env.step(data)["next"]
    assert out["terminated"].reshape(-1).tolist() == [True, False, False, True]
    assert out["truncated"].reshape(-1).tolist() == [False, True, True, False]

    # A collector-style rollout restarts dreams as they end.
    rollout = DreamTorchRLEnv(
        _Line(), _episodes(), num_envs=4, max_episode_steps=3, seed=1
    ).rollout(8, break_when_any_done=False)
    assert rollout.batch_size == torch.Size([4, 8])
    assert int(rollout["next", "truncated"].sum()) >= 4
    assert len(tensordict_to_episodes(rollout)) >= 8


def test_a_model_whose_state_grows_dreams_too() -> None:
    env = DreamTorchRLEnv(
        _Window(), _episodes(), num_envs=2, max_episode_steps=2, seed=0
    )
    rollout = env.rollout(5, break_when_any_done=False)
    assert rollout["next", "pixels"].shape == (2, 5, 3, 8, 8)


def test_a_model_without_rewards_needs_a_reward_function() -> None:
    with pytest.raises(ValueError, match="reward_fn"):
        DreamTorchRLEnv(_Line(reward=False), _episodes(), num_envs=2)
    env = DreamTorchRLEnv(
        _Line(reward=False),
        _episodes(),
        num_envs=2,
        reward_fn=lambda frames, actions: frames[:, 0, 0, 0] / LEVEL,
        seed=0,
    )
    data = env.reset()
    data["action"] = torch.ones(2, dtype=torch.int64)
    out = env.step(data)["next"]
    np.testing.assert_array_equal(
        out["reward"].reshape(-1).numpy(), out["pixels"][:, 0, 0, 0].numpy() / LEVEL
    )
