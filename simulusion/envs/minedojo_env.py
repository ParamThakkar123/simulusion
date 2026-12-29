"""MineDojo adapter for Simulusion image-based agents.

MineDojo (Fan et al., NeurIPS 2022) is a Minecraft research suite built on
Malmo: 1,500+ programmatic tasks (``harvest_*``, ``combat_*``, ``techtree_*``,
``survival_*``), 1,500+ creative tasks described in natural language, and the
open-ended ``playthrough`` task. ``minedojo.make(task_id, image_size=...)``
builds one.

MineDojo's agent-facing action space is ``MultiDiscrete([3, 3, 4, P, Y, 8,
244, 36])`` (``ARNNWrapper``, with ``P = Y = 360 / cam_interval + 1`` camera
bins, 25 at the default 15 degrees):

====  ===========================================================
idx   meaning
====  ===========================================================
0     0 noop, 1 forward, 2 back
1     0 noop, 1 left, 2 right
2     0 noop, 1 jump, 2 sneak, 3 sprint
3     camera pitch bin; delta = bin * cam_interval - 180, (P-1)/2 is 0
4     camera yaw bin, same encoding
5     0 noop, 1 use, 2 drop, 3 attack, 4 craft, 5 equip, 6 place, 7 destroy
6     craft / smelt target, an index into ``ALL_CRAFT_SMELT_ITEMS``
7     inventory slot for equip / place / destroy
====  ===========================================================

A categorical policy over that product (~2 x 10^7 joint actions) is not
practical, so :class:`MineDojoEnv` exposes a curated ``Discrete`` set of
MultiDiscrete vectors (:data:`MINEDOJO_ACTION_SET`) as a one-hot action, the
same contract as Crafter, Craftax and Minecraft Diamond. Task-specific verbs
(craft a planks, place a crafting table from slot 3, ...) are appended with
``craft_items``, ``equip_slots``, ``place_slots`` or a full ``action_set``.
``action_mode="multi_discrete"`` passes MineDojo's native vector through
unchanged instead, for policies with one head per component.

Observations follow the image contract: ``{"image": (3, H, W) uint8}``. The
raw ``inventory``, ``life_stats`` and ``location_stats`` entries ride along in
the step info.

MineDojo tasks end when the player dies or the task's success criteria are met
(both are terminations). MineDojo itself has no time limit; ``length`` adds
one, reported as a truncation, matching the MineDojo paper's per-task step
budgets.

MineDojo is not installable on the Python versions Simulusion supports (it
pins ``gym==0.21.0`` and needs JDK 8), so there is no ``minedojo`` extra. On a
Python 3.9 environment with MineDojo installed, this module works as is.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np

from simulusion.envs._actions import encode_discrete_action
from simulusion.envs._contract import finalize_step_info
from simulusion.envs._images import to_chw_uint8, to_hwc_uint8

#: MineDojo's default camera discretisation, in degrees per bin.
DEFAULT_CAM_INTERVAL = 15.0

#: Number of functional-action categories (index 5 of the native vector).
MINEDOJO_FUNCTIONAL_ACTIONS = (
    "no_op",
    "use",
    "drop",
    "attack",
    "craft",
    "equip",
    "place",
    "destroy",
)

#: Inventory slots addressable by equip / place / destroy (index 7).
MINEDOJO_INVENTORY_SLOTS = 36

# A curated action is a name plus the components it sets, as
# ``{component_index: value}``. Camera components (3, 4) are given in bins
# relative to the centre (0 = no turn); everything else is the raw value.
# Unset components take MineDojo's no-op value.
MinedojoAction = tuple[str, Mapping[int, int]]

#: The default discrete action set: movement, the two interaction verbs, and a
#: one-bin camera turn in each direction. Pitch is Minecraft's: negative looks up.
MINEDOJO_ACTION_SET: tuple[MinedojoAction, ...] = (
    ("noop", {}),
    ("forward", {0: 1}),
    ("back", {0: 2}),
    ("left", {1: 1}),
    ("right", {1: 2}),
    ("jump", {2: 1}),
    ("forward_jump", {0: 1, 2: 1}),
    ("sneak", {2: 2}),
    ("sprint_forward", {0: 1, 2: 3}),
    ("attack", {5: 3}),
    ("use", {5: 1}),
    ("camera_up", {3: -1}),
    ("camera_down", {3: 1}),
    ("camera_left", {4: -1}),
    ("camera_right", {4: 1}),
)

#: Commonly used MineDojo programmatic task ids, for discovery. Any id that
#: ``minedojo.make`` accepts works, including ``creative:<n>`` and the meta
#: tasks ``harvest`` / ``combat`` / ``techtree`` / ``survival``.
MINEDOJO_TASKS = (
    "harvest_milk",
    "harvest_wool_with_shears_and_sheep",
    "harvest_1_log",
    "harvest_1_double_plant",
    "harvest_1_sapling",
    "combat_spider_plains_diamond_armors_diamond_sword_shield",
    "combat_zombie_plains_iron_armors_iron_sword_shield",
    "techtree_from_barehand_to_wooden_pickaxe",
    "techtree_from_barehand_to_stone_pickaxe",
    "techtree_from_wood_to_iron_sword",
    "survival",
    "playthrough",
)


def _require_minedojo() -> Any:
    from simulusion.envs.brax_env import _require_module

    return _require_module(
        "minedojo",
        "MineDojo has no Simulusion extra: it pins gym==0.21.0 and needs JDK 8, "
        "so install it by hand in a Python 3.9 environment "
        "(https://docs.minedojo.org/sections/getting_started/install.html).",
    )


def _camera_bins(cam_interval: float) -> int:
    return int(np.ceil(360.0 / float(cam_interval))) + 1


def minedojo_noop(cam_interval: float = DEFAULT_CAM_INTERVAL) -> np.ndarray:
    """MineDojo's no-op action vector, ``[0, 0, 0, c, c, 0, 0, 0]``."""
    centre = (_camera_bins(cam_interval) - 1) // 2
    return np.array([0, 0, 0, centre, centre, 0, 0, 0], dtype=np.int64)


def craft_item_names() -> list[str]:
    """MineDojo's craft / smelt targets, indexed like component 6.

    Requires MineDojo: the list is read from ``minedojo.sim.mc_meta.mc``.
    """
    _require_minedojo()
    from minedojo.sim.mc_meta import mc

    return list(mc.ALL_CRAFT_SMELT_ITEMS)


def build_minedojo_action_set(
    *,
    base: Sequence[MinedojoAction] = MINEDOJO_ACTION_SET,
    craft_items: Sequence[str | int] = (),
    equip_slots: Sequence[int] = (),
    place_slots: Sequence[int] = (),
    craft_item_list: Sequence[str] | None = None,
) -> tuple[MinedojoAction, ...]:
    """Extend a base action set with craft, equip and place actions.

    Args:
        base: The movement / camera / interaction actions to start from.
        craft_items: Items to craft or smelt, by MineDojo name (``"planks"``,
            ``"crafting_table"``, ``"wooden_pickaxe"``, ...) or by index into
            the craft list.
        equip_slots: Inventory slots (0-35) to add an equip action for.
        place_slots: Inventory slots (0-35) to add a place action for.
        craft_item_list: The craft list names resolve against. Defaults to
            MineDojo's own, which needs MineDojo installed; pass it explicitly
            (or use indices) to build a set without MineDojo.
    """
    actions = list(base)
    if craft_items:
        names: list[str] | None = None
        for item in craft_items:
            if isinstance(item, (int, np.integer)):
                index, label = int(item), f"craft_{int(item)}"
            else:
                if names is None:
                    names = list(
                        craft_item_list
                        if craft_item_list is not None
                        else craft_item_names()
                    )
                key = str(item).strip().lower().replace(" ", "_")
                if key not in names:
                    raise ValueError(
                        f"{item!r} is not a MineDojo craft/smelt target. "
                        "See simulusion.envs.minedojo_env.craft_item_names()."
                    )
                index, label = names.index(key), f"craft_{key}"
            actions.append((label, {5: 4, 6: index}))
    for verb, code, slots in (("equip", 5, equip_slots), ("place", 6, place_slots)):
        for slot in slots:
            slot = int(slot)
            if not 0 <= slot < MINEDOJO_INVENTORY_SLOTS:
                raise ValueError(
                    f"Inventory slot {slot} out of range 0-"
                    f"{MINEDOJO_INVENTORY_SLOTS - 1}."
                )
            actions.append((f"{verb}_slot_{slot}", {5: code, 7: slot}))
    names_seen = [name for name, _ in actions]
    duplicates = sorted({n for n in names_seen if names_seen.count(n) > 1})
    if duplicates:
        raise ValueError(f"Duplicate action names: {', '.join(duplicates)}.")
    return tuple(actions)


def minedojo_action_vector(
    settings: Mapping[int, int], cam_interval: float = DEFAULT_CAM_INTERVAL
) -> np.ndarray:
    """The native MultiDiscrete vector for one curated action."""
    vector = minedojo_noop(cam_interval)
    bins = _camera_bins(cam_interval)
    for component, value in settings.items():
        component = int(component)
        if not 0 <= component < 8:
            raise ValueError(f"MineDojo action component {component} out of 0-7.")
        if component in (3, 4):
            vector[component] = int(
                np.clip(vector[component] + int(value), 0, bins - 1)
            )
        else:
            vector[component] = int(value)
    return vector


class MineDojoEnv:
    """A MineDojo task with Simulusion's image observation and action contract.

    Args:
        task_id: Any id ``minedojo.make`` accepts, e.g. ``"harvest_milk"``,
            ``"techtree_from_barehand_to_wooden_pickaxe"``, ``"creative:0"``.
        seed: Simulator seed, forwarded as ``seed`` to ``minedojo.make``.
        world_seed: Minecraft world seed (a string in MineDojo).
        size: Output image size ``(height, width)``. MineDojo renders at
            ``render_size`` and the frame is resized to ``size``.
        render_size: The ``image_size`` MineDojo renders at. Defaults to
            ``size``; the MineDojo paper renders at ``(160, 256)``.
        length: Step limit per episode, reported as a truncation. ``None`` for
            no limit (MineDojo has none of its own).
        action_mode: ``"discrete"`` (one-hot over the curated set) or
            ``"multi_discrete"`` (MineDojo's native vector, passed through).
        action_set: Replaces the curated set entirely; see
            :func:`build_minedojo_action_set`.
        craft_items, equip_slots, place_slots: Appended to the default set
            when ``action_set`` is not given.
        cam_interval: Degrees per camera bin, forwarded to ``minedojo.make``.
        env: An already-built MineDojo environment (``ARNNWrapper``), used
            instead of calling ``minedojo.make``.
        **make_kwargs: Further ``minedojo.make`` arguments (``fast_reset``,
            ``specified_biome``, ``use_voxel``, ...).
    """

    def __init__(
        self,
        task_id: str = "harvest_milk",
        seed: int = 0,
        world_seed: str | int | None = None,
        size: tuple[int, int] = (64, 64),
        render_size: tuple[int, int] | None = None,
        length: int | None = None,
        action_mode: str = "discrete",
        action_set: Sequence[MinedojoAction] | None = None,
        craft_items: Sequence[str | int] = (),
        equip_slots: Sequence[int] = (),
        place_slots: Sequence[int] = (),
        cam_interval: float = DEFAULT_CAM_INTERVAL,
        env: Any | None = None,
        **make_kwargs: Any,
    ) -> None:
        from simulusion.envs._spaces import OneHotActionSpace, image_space
        from simulusion.utils.gym_compat import gym

        mode = str(action_mode).lower().replace("-", "_")
        if mode not in ("discrete", "multi_discrete"):
            raise ValueError(
                f"action_mode must be 'discrete' or 'multi_discrete'; got {action_mode!r}."
            )
        self.task_id = str(task_id)
        self.action_mode = mode
        self._seed = int(seed)
        self._size = (int(size[0]), int(size[1]))
        self._length = None if length is None else int(length)
        self._cam_interval = float(cam_interval)

        if env is None:
            minedojo = _require_minedojo()
            kwargs = dict(make_kwargs)
            kwargs["image_size"] = tuple(render_size or self._size)
            kwargs["seed"] = self._seed
            if world_seed is not None:
                kwargs["world_seed"] = str(world_seed)
            env = minedojo.make(self.task_id, cam_interval=self._cam_interval, **kwargs)
        self._env: Any = env

        native_space = getattr(env, "action_space", None)
        nvec = getattr(native_space, "nvec", None)
        if nvec is None or len(nvec) != 8:
            raise ValueError(
                "MineDojoEnv expects MineDojo's MultiDiscrete action space with 8 "
                f"components (minedojo.make's ARNNWrapper); got {native_space!r}."
            )
        self._nvec = np.asarray(nvec, dtype=np.int64)

        if action_set is not None:
            self._action_set = tuple(action_set)
        else:
            self._action_set = build_minedojo_action_set(
                craft_items=craft_items,
                equip_slots=equip_slots,
                place_slots=place_slots,
            )
        self._vectors = np.stack(
            [minedojo_action_vector(s, self._cam_interval) for _, s in self._action_set]
        )
        too_big = (self._vectors >= self._nvec[None, :]).any(axis=1)
        if too_big.any():
            bad = [self._action_set[i][0] for i in np.flatnonzero(too_big)]
            raise ValueError(
                f"Actions {bad} exceed MineDojo's action space nvec={self._nvec.tolist()}."
            )

        if mode == "discrete":
            self._action_space: Any = OneHotActionSpace(
                len(self._action_set), seed=self._seed
            )
        else:
            self._action_space = gym.spaces.MultiDiscrete(self._nvec, seed=self._seed)
        self._observation_space = gym.spaces.Dict({"image": image_space(self._size)})
        self._last_frame: np.ndarray | None = None
        self._steps = 0

    @property
    def observation_space(self) -> Any:
        return self._observation_space

    @property
    def action_space(self) -> Any:
        return self._action_space

    @property
    def action_names(self) -> list[str]:
        """Names of the curated discrete actions, indexed like the one-hot vector."""
        return [name for name, _ in self._action_set]

    @property
    def prompt(self) -> str | None:
        """The task's natural-language prompt, when MineDojo provides one."""
        for attr in ("task_prompt", "prompt"):
            value = getattr(self._env, attr, None)
            if isinstance(value, str):
                return value
        getter = getattr(self._env, "get_prompt", None)
        if callable(getter):
            try:
                value = getter()
            except Exception:  # noqa: BLE001 - meta tasks need template kwargs
                return None
            return value if isinstance(value, str) else None
        return None

    def translate_action(self, action: Any) -> tuple[np.ndarray, Any]:
        """Map an agent action to ``(native MultiDiscrete vector, model action)``."""
        if self.action_mode == "multi_discrete":
            vector = np.asarray(action).reshape(-1).astype(np.int64)
            if vector.shape != (8,):
                raise ValueError(
                    f"A MineDojo multi_discrete action has 8 components; got {vector.shape}."
                )
            if (vector < 0).any() or (vector >= self._nvec).any():
                raise ValueError(
                    f"Action {vector.tolist()} outside nvec={self._nvec.tolist()}."
                )
            return vector, vector.copy()
        index, model_action = encode_discrete_action(action, len(self._action_set))
        return self._vectors[index].copy(), (index, model_action)

    def _observe(self, observation: Mapping[str, Any]) -> dict[str, np.ndarray]:
        if "rgb" not in observation:
            raise KeyError(
                f"MineDojo observation has no 'rgb' key; got {sorted(observation)}."
            )
        self._last_frame = to_hwc_uint8(observation["rgb"])
        return {"image": to_chw_uint8(self._last_frame, self._size)}

    @staticmethod
    def _extras(observation: Mapping[str, Any]) -> dict[str, Any]:
        return {
            key: observation[key]
            for key in ("inventory", "life_stats", "location_stats")
            if key in observation
        }

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        if seed is not None:
            self._seed = int(seed)
            seeder = getattr(self._env, "seed", None)
            if callable(seeder):
                seeder(self._seed)
            self._action_space.seed(self._seed)
        result: Any = self._env.reset()
        # MineDojo uses the gym 0.21 API (obs only); accept (obs, info) too.
        if isinstance(result, tuple) and len(result) == 2:
            result = result[0]
        self._steps = 0
        return self._observe(result)

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        vector, model_action = self.translate_action(action)
        result = self._env.step(vector)
        if len(result) == 5:
            observation, reward, terminated, truncated, info = result
            ended = bool(terminated) or bool(truncated)
        else:
            observation, reward, ended, info = result
            terminated, truncated = bool(ended), False
        self._steps += 1
        time_up = self._length is not None and self._steps >= self._length
        terminated = bool(terminated)
        truncated = bool(truncated) or (time_up and not terminated)
        done = terminated or truncated
        info = dict(info or {})
        info.update(self._extras(observation))
        success = getattr(self._env, "is_successful", None)
        if isinstance(success, (bool, np.bool_)):
            info["success"] = bool(success)
        info = finalize_step_info(
            info,
            done=done,
            terminated=terminated,
            truncated=truncated,
            discount=np.array(0.0 if terminated else 1.0, np.float32),
        )
        info["native_action"] = vector
        if self.action_mode == "discrete":
            index, encoded = model_action
            info["action"] = encoded
            info["executed_action"] = index
        else:
            info["action"] = model_action
            info["executed_action"] = vector
        return self._observe(observation), float(reward), done, info

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray:
        if self._last_frame is None:
            raise RuntimeError("No frame available. Call reset() before render().")
        return self._last_frame.copy()

    def close(self) -> None:
        close = getattr(self._env, "close", None)
        if callable(close):
            close()


def make_minedojo_env(env_id: str = "harvest_milk", **kwargs: Any) -> MineDojoEnv:
    """Create a MineDojo task, e.g. ``make_minedojo_env("harvest_milk", seed=0)``."""
    return MineDojoEnv(env_id, **kwargs)


__all__ = [
    "DEFAULT_CAM_INTERVAL",
    "MINEDOJO_ACTION_SET",
    "MINEDOJO_FUNCTIONAL_ACTIONS",
    "MINEDOJO_INVENTORY_SLOTS",
    "MINEDOJO_TASKS",
    "MineDojoEnv",
    "build_minedojo_action_set",
    "craft_item_names",
    "make_minedojo_env",
    "minedojo_action_vector",
    "minedojo_noop",
]
