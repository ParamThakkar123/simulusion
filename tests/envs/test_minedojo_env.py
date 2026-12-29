"""Tests for the MineDojo adapter.

MineDojo cannot be installed in CI (gym==0.21.0, JDK 8, a Minecraft client), so
these drive a fake that reproduces what ``minedojo.make`` returns: an
``ARNNWrapper`` with ``MultiDiscrete([3, 3, 4, P, Y, 8, 244, 36])`` actions
(``no_op()`` included), ``{"rgb": (3, H, W) uint8, "inventory", ...}``
observations, the gym 0.21 4-tuple step and the ``is_successful`` flag.
"""

from __future__ import annotations

import math
import types

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from simulusion.envs import make_env  # noqa: E402
from simulusion.envs import minedojo_env  # noqa: E402
from simulusion.envs.minedojo_env import (  # noqa: E402
    MINEDOJO_ACTION_SET,
    MineDojoEnv,
    build_minedojo_action_set,
    make_minedojo_env,
    minedojo_action_vector,
    minedojo_noop,
)

CRAFT_LIST = ["planks", "stick", "crafting_table", "wooden_pickaxe"]


class FakeMineDojo:
    """Mimics ``minedojo.make(task_id, image_size=..., cam_interval=...)``."""

    def __init__(
        self,
        image_size=(160, 256),
        cam_interval=15,
        success_at=None,
        die_at=None,
        **kwargs,
    ):
        bins = math.ceil(360 / cam_interval) + 1
        self.action_space = gym.spaces.MultiDiscrete([3, 3, 4, bins, bins, 8, 244, 36])
        self._noop = np.array([0, 0, 0, (bins - 1) // 2, (bins - 1) // 2, 0, 0, 0])
        self.action_space.no_op = lambda: self._noop.copy()
        self.image_size = tuple(image_size)
        self.kwargs = kwargs
        self.success_at = success_at
        self.die_at = die_at
        self.received: list[np.ndarray] = []
        self.is_successful = False
        self.t = 0
        self.closed = False
        self.seeds: list[int] = []

    def _obs(self):
        h, w = self.image_size
        return {
            "rgb": np.full((3, h, w), self.t % 250, dtype=np.uint8),
            "inventory": {"name": ["air"] * 36, "quantity": np.zeros(36)},
            "life_stats": {"life": np.array([20.0])},
            "location_stats": {"pos": np.zeros(3)},
        }

    def seed(self, seed):
        self.seeds.append(seed)

    def reset(self):
        self.t = 0
        self.is_successful = False
        return self._obs()

    def step(self, action):
        # ARNNWrapper asserts the vector is in its space.
        assert self.action_space.contains(np.asarray(action)), action
        self.received.append(np.asarray(action).copy())
        self.t += 1
        self.is_successful = self.success_at is not None and self.t >= self.success_at
        dead = self.die_at is not None and self.t >= self.die_at
        reward = 1.0 if self.is_successful else 0.0
        return self._obs(), reward, bool(self.is_successful or dead), {"t": self.t}

    def get_prompt(self):
        return "obtain milk from a cow"

    def close(self):
        self.closed = True


def _env(**kwargs):
    fake_kwargs = {k: kwargs.pop(k) for k in ("success_at", "die_at") if k in kwargs}
    fake = FakeMineDojo(cam_interval=kwargs.get("cam_interval", 15), **fake_kwargs)
    return MineDojoEnv("harvest_milk", env=fake, **kwargs), fake


def _one_hot(env, name):
    action = -np.ones(env.action_space.n, np.float32)
    action[env.action_names.index(name)] = 1.0
    return action


class TestActionVectors:
    def test_noop_is_minedojo_noop(self):
        assert minedojo_noop().tolist() == [0, 0, 0, 12, 12, 0, 0, 0]
        assert minedojo_action_vector({}).tolist() == minedojo_noop().tolist()

    @pytest.mark.parametrize(
        "name,expected",
        [
            ("forward", [1, 0, 0, 12, 12, 0, 0, 0]),
            ("back", [2, 0, 0, 12, 12, 0, 0, 0]),
            ("left", [0, 1, 0, 12, 12, 0, 0, 0]),
            ("right", [0, 2, 0, 12, 12, 0, 0, 0]),
            ("forward_jump", [1, 0, 1, 12, 12, 0, 0, 0]),
            ("sprint_forward", [1, 0, 3, 12, 12, 0, 0, 0]),
            ("attack", [0, 0, 0, 12, 12, 3, 0, 0]),
            ("use", [0, 0, 0, 12, 12, 1, 0, 0]),
            # one 15-degree bin; negative pitch looks up
            ("camera_up", [0, 0, 0, 11, 12, 0, 0, 0]),
            ("camera_down", [0, 0, 0, 13, 12, 0, 0, 0]),
            ("camera_left", [0, 0, 0, 12, 11, 0, 0, 0]),
            ("camera_right", [0, 0, 0, 12, 13, 0, 0, 0]),
        ],
    )
    def test_default_set(self, name, expected):
        settings = dict(MINEDOJO_ACTION_SET)[name]
        assert minedojo_action_vector(settings).tolist() == expected

    def test_camera_centre_follows_interval(self):
        # 30 degrees per bin -> 13 bins, centre 6
        assert minedojo_noop(30).tolist()[3:5] == [6, 6]
        assert minedojo_action_vector({4: 1}, 30).tolist()[4] == 7

    def test_craft_by_name_and_index(self):
        actions = build_minedojo_action_set(
            craft_items=["crafting_table", 0], craft_item_list=CRAFT_LIST
        )
        named = dict(actions)
        assert named["craft_crafting_table"] == {5: 4, 6: 2}
        assert named["craft_0"] == {5: 4, 6: 0}

    def test_unknown_craft_item(self):
        with pytest.raises(ValueError, match="not a MineDojo craft"):
            build_minedojo_action_set(
                craft_items=["diamond_hoe"], craft_item_list=CRAFT_LIST
            )

    def test_equip_and_place_slots(self):
        named = dict(build_minedojo_action_set(equip_slots=[0], place_slots=[3]))
        assert minedojo_action_vector(named["equip_slot_0"]).tolist()[5:] == [5, 0, 0]
        assert minedojo_action_vector(named["place_slot_3"]).tolist()[5:] == [6, 0, 3]

    def test_bad_slot_and_duplicates(self):
        with pytest.raises(ValueError, match="out of range"):
            build_minedojo_action_set(place_slots=[36])
        with pytest.raises(ValueError, match="Duplicate"):
            build_minedojo_action_set(equip_slots=[1, 1])


class TestMineDojoEnv:
    def test_spaces_and_reset(self):
        env, _ = _env(size=(64, 64))
        assert env.action_space.n == len(MINEDOJO_ACTION_SET)
        assert getattr(env.action_space, "one_hot", False)
        obs = env.reset()
        assert obs["image"].shape == (3, 64, 64) and obs["image"].dtype == np.uint8
        assert env.observation_space.contains(obs)
        assert env.render().shape == (160, 256, 3)

    def test_one_hot_and_index_actions_reach_minedojo(self):
        env, fake = _env()
        env.reset()
        _, _, _, info = env.step(_one_hot(env, "camera_right"))
        assert fake.received[-1].tolist() == [0, 0, 0, 12, 13, 0, 0, 0]
        assert info["executed_action"] == env.action_names.index("camera_right")
        assert info["native_action"].tolist() == fake.received[-1].tolist()
        env.step(env.action_names.index("attack"))
        assert fake.received[-1].tolist() == [0, 0, 0, 12, 12, 3, 0, 0]

    def test_step_contract_and_extras(self):
        env, _ = _env()
        env.reset()
        obs, reward, done, info = env.step(0)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float) and done is False
        assert info["terminated"] is False and info["truncated"] is False
        assert info["discount"].dtype == np.float32 and info["discount"] == 1.0
        assert {"inventory", "life_stats", "location_stats"} <= set(info)
        assert info["success"] is False

    def test_success_is_a_termination(self):
        env, _ = _env(success_at=2)
        env.reset()
        env.step(0)
        _, reward, done, info = env.step(0)
        assert done and info["terminated"] and not info["truncated"]
        assert info["success"] is True and reward == 1.0
        assert info["discount"] == 0.0

    def test_death_is_a_termination(self):
        env, _ = _env(die_at=1)
        env.reset()
        _, _, done, info = env.step(0)
        assert done and info["terminated"] and info["success"] is False

    def test_length_is_a_truncation(self):
        env, _ = _env(length=3)
        env.reset()
        for _ in range(2):
            assert env.step(0)[2] is False
        _, _, done, info = env.step(0)
        assert done and info["truncated"] and not info["terminated"]
        assert info["discount"] == 1.0
        env.reset()
        assert env.step(0)[2] is False  # the counter restarts

    def test_multi_discrete_passthrough(self):
        env, fake = _env(action_mode="multi_discrete")
        assert isinstance(env.action_space, gym.spaces.MultiDiscrete)
        env.reset()
        vector = np.array([1, 2, 3, 0, 24, 4, 100, 35])
        _, _, _, info = env.step(vector)
        assert fake.received[-1].tolist() == vector.tolist()
        assert info["action"].tolist() == vector.tolist()
        with pytest.raises(ValueError, match="outside nvec"):
            env.step(np.array([3, 0, 0, 0, 0, 0, 0, 0]))
        with pytest.raises(ValueError, match="8 components"):
            env.step(np.zeros(3))

    def test_custom_cam_interval(self):
        env, fake = _env(cam_interval=30)
        env.reset()
        env.step(env.action_names.index("camera_up"))
        assert fake.received[-1].tolist()[3:5] == [5, 6]

    def test_rejects_non_minedojo_action_space(self):
        fake = FakeMineDojo()
        fake.action_space = gym.spaces.Discrete(4)
        with pytest.raises(ValueError, match="MultiDiscrete"):
            MineDojoEnv(env=fake)

    def test_prompt_and_close(self):
        env, fake = _env()
        assert env.prompt == "obtain milk from a cow"
        env.close()
        assert fake.closed

    def test_reset_seed_reaches_minedojo(self):
        env, fake = _env()
        env.reset(seed=7)
        assert fake.seeds == [7]


class TestConstruction:
    @pytest.fixture
    def fake_minedojo(self, monkeypatch):
        made = []

        def make(task_id, *args, cam_interval=15, **kwargs):
            env = FakeMineDojo(cam_interval=cam_interval, **kwargs)
            made.append((task_id, cam_interval, kwargs, env))
            return env

        module = types.SimpleNamespace(make=make)
        monkeypatch.setattr(minedojo_env, "_require_minedojo", lambda: module)
        return made

    def test_make_passes_image_size_and_seeds(self, fake_minedojo):
        env = make_minedojo_env(
            "harvest_milk", seed=3, world_seed=42, size=(64, 64), render_size=(160, 256)
        )
        task_id, cam_interval, kwargs, _ = fake_minedojo[0]
        assert task_id == "harvest_milk" and cam_interval == 15.0
        assert kwargs["image_size"] == (160, 256)
        assert kwargs["seed"] == 3 and kwargs["world_seed"] == "42"
        assert env.reset()["image"].shape == (3, 64, 64)

    def test_render_size_defaults_to_size(self, fake_minedojo):
        make_minedojo_env("harvest_milk", size=(96, 96))
        assert fake_minedojo[0][2]["image_size"] == (96, 96)

    def test_make_env_backend(self, fake_minedojo):
        env = make_env("harvest_milk", backend="minedojo")
        assert isinstance(env, MineDojoEnv)

    def test_dreamer_make_env(self, fake_minedojo):
        from simulusion.configs.dreamer_config import DreamerConfig
        from simulusion.models.dreamer import make_env as dreamer_make_env

        cfg = DreamerConfig()
        cfg.env_backend = "minedojo"
        cfg.env = "harvest_milk"
        cfg.action_repeat = 1
        env = dreamer_make_env(cfg)
        obs = env.reset()
        assert obs["image"].shape[0] == 3
        obs, _, _, info = env.step(env.action_space.sample())
        assert "discount" in info

    def test_missing_minedojo_is_actionable(self):
        import importlib.util

        if importlib.util.find_spec("minedojo") is not None:
            pytest.skip("minedojo is installed")
        with pytest.raises(ImportError, match="MineDojo has no Simulusion extra"):
            MineDojoEnv("harvest_milk")
