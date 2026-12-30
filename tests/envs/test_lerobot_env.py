"""The lerobot environment backend, on stand-ins for gym-pusht and gym-aloha."""

from __future__ import annotations

import sys
import types
from typing import Any

import gymnasium as gym
import numpy as np
import pytest

import simulusion
from simulusion.envs import lerobot_env
from simulusion.envs.lerobot_env import LeRobotEnv, list_lerobot_envs, make_lerobot_env


class _FakeRobot(gym.Env):
    """What LeRobot's packages return: ``pixels`` and ``agent_pos``."""

    def __init__(
        self,
        obs_type: str = "pixels_agent_pos",
        render_mode: str = "rgb_array",
        cameras: tuple[str, ...] = (),
    ) -> None:
        self.obs_type = obs_type
        self.render_mode = render_mode
        self.cameras = cameras
        image = gym.spaces.Box(0, 255, (32, 48, 3), np.uint8)
        pixels: gym.Space = (
            gym.spaces.Dict({name: image for name in cameras}) if cameras else image
        )
        spaces: dict[str, gym.Space] = {"pixels": pixels}
        if obs_type == "pixels_agent_pos":
            spaces["agent_pos"] = gym.spaces.Box(-1, 1, (2,), np.float64)
        self.observation_space = gym.spaces.Dict(spaces)
        self.action_space = gym.spaces.Box(0.0, 512.0, (2,), np.float32)
        self.t = 0

    def _obs(self) -> dict[str, Any]:
        def view(level: int) -> np.ndarray:
            return np.full((32, 48, 3), level, np.uint8)

        obs: dict[str, Any] = {
            "pixels": {name: view(50 * (i + 1)) for i, name in enumerate(self.cameras)}
            if self.cameras
            else view(10 * self.t)
        }
        if self.obs_type == "pixels_agent_pos":
            obs["agent_pos"] = np.array([self.t, -self.t], np.float64)
        return obs

    def reset(self, *, seed: int | None = None, options: Any = None):
        self.t = 0
        return self._obs(), {}

    def step(self, action: Any):
        self.t += 1
        self.last_action = np.asarray(action)
        return self._obs(), 1.0, self.t >= 3, False, {"is_success": self.t >= 3}


@pytest.fixture
def packages(monkeypatch: pytest.MonkeyPatch) -> None:
    """Importable stand-ins that register their Gymnasium ids, as the real ones do."""
    for name, gym_id, kwargs in (
        ("gym_pusht", "gym_pusht/PushT-v0", {}),
        ("gym_aloha", "gym_aloha/AlohaInsertion-v0", {"cameras": ("top", "wrist")}),
    ):
        monkeypatch.setitem(sys.modules, name, types.ModuleType(name))
        if gym_id not in gym.registry:
            gym.register(gym_id, entry_point=_FakeRobot, kwargs=kwargs)
        monkeypatch.setitem(gym.registry, gym_id, gym.registry[gym_id])


def test_pusht_gives_the_camera_and_the_robot_position(packages: None) -> None:
    env = simulusion.make_env("pusht", backend="lerobot", size=(16, 24))
    assert isinstance(env, LeRobotEnv)
    assert env.observation_space["image"].shape == (3, 16, 24)
    assert env.observation_space["state"].shape == (2,)
    obs = env.reset()
    assert obs["image"].shape == (3, 16, 24) and obs["image"].dtype == np.uint8
    assert obs["state"].dtype == np.float32

    # Actions keep the environment's own bounds (pixels on the table, not [-1, 1]).
    assert float(env.action_space.high[0]) == 512.0
    obs, reward, done, info = env.step(np.array([300.0, 900.0]))
    np.testing.assert_array_equal(env._env.unwrapped.last_action, [300.0, 512.0])
    np.testing.assert_array_equal(obs["state"], [1.0, -1.0])
    assert (reward, done, info["is_success"]) == (1.0, False, False)
    env.step(env.action_space.sample())
    _, _, done, info = env.step(env.action_space.sample())
    assert done and info["is_success"] and info["terminated"]


def test_a_camera_is_picked_where_there_are_several(packages: None) -> None:
    env = make_lerobot_env("aloha", size=(32, 48))
    assert env.cameras == ["top", "wrist"]
    assert int(env.reset()["image"][0, 0, 0]) == 50  # the first in name order
    wrist = make_lerobot_env(
        "gym_aloha/AlohaInsertion-v0", size=(32, 48), camera="wrist"
    )
    assert int(wrist.reset()["image"][0, 0, 0]) == 100
    with pytest.raises(KeyError, match="top, wrist"):
        make_lerobot_env("aloha", camera="front").reset()


def test_pixels_alone_have_no_state(packages: None) -> None:
    env = make_lerobot_env("pusht", obs_type="pixels")
    assert "state" not in env.observation_space.spaces
    assert set(env.reset()) == {"image"}


def test_names_and_a_missing_package_are_explained(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert "pusht" in list_lerobot_envs() and "xarm" in list_lerobot_envs()
    assert "lerobot" in simulusion.list_env_backends()
    with pytest.raises(ValueError, match="aloha-transfer-cube"):
        make_lerobot_env("so100")
    monkeypatch.setitem(
        lerobot_env.LEROBOT_ENVS, "pusht", ("gym_not_here", "gym_not_here/X-v0")
    )
    with pytest.raises(ImportError, match="pip install gym-not-here"):
        make_lerobot_env("pusht")
