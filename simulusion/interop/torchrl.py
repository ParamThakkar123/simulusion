"""TorchRL interop: episodes, environments and world models as TorchRL objects.

`TorchRL`_ trains on ``TensorDict`` data and ``EnvBase`` environments. This
module turns Simulusion's into them, and TorchRL's data back into episodes.
Needs ``pip install simulusion[torchrl]``.

**Data.** An episode becomes a ``TensorDict`` of its transitions, in TorchRL's
layout (``pixels``, ``action``, ``("next", "reward")`` ...), and a set of
episodes a replay buffer that samples transitions or fixed-length slices:

.. code-block:: python

    from simulusion.data import EpisodeFolder
    from simulusion.interop.torchrl import episodes_to_replay_buffer

    buffer = episodes_to_replay_buffer(
        EpisodeFolder("data/pong"), slice_len=16, batch_size=256
    )
    batch = buffer.sample()          # 16 slices of 16 steps
    batch["pixels"]                  # (256, C, H, W) uint8

:func:`tensordict_to_episodes` goes back: what a TorchRL collector gathered
becomes episodes a world model trains on.

**Environments.** :func:`to_torchrl_env` wraps an environment made by
:func:`simulusion.make_env`. :class:`DreamTorchRLEnv` is a batched TorchRL
environment inside a world model: every step is one model call for all dreams,
so a TorchRL collector and loss train a policy in imagination.

.. code-block:: python

    from simulusion.interop.torchrl import DreamTorchRLEnv

    env = DreamTorchRLEnv("runs/iris/world_model", starts="data/pong",
                          num_envs=64, max_episode_steps=200)
    rollout = env.rollout(50, break_when_any_done=False)

.. _TorchRL: https://github.com/pytorch/rl
"""

from __future__ import annotations

from collections.abc import Iterable
from typing import Any, Optional, Union

import gymnasium as gym
import numpy as np
import torch

from simulusion.data.episode import Episode

try:
    from tensordict import TensorDict, TensorDictBase
    from torchrl.data import (
        Bounded,
        Categorical,
        Composite,
        LazyTensorStorage,
        TensorDictReplayBuffer,
        Unbounded,
    )
    from torchrl.data.replay_buffers.samplers import RandomSampler, SliceSampler
    from torchrl.envs import EnvBase
except ModuleNotFoundError as exc:  # pragma: no cover - without the extra
    raise ModuleNotFoundError(
        "simulusion.interop.torchrl needs TorchRL: pip install simulusion[torchrl]",
        name=exc.name or "torchrl",
    ) from exc

#: Root keys of an episode's TensorDict that are not observations.
_RESERVED = ("action", "episode", "next", "done", "terminated", "truncated", "reward")


# ---------------------------------------------------------------------- data


def episode_to_tensordict(
    episode: Episode, *, episode_id: int = 0, pixels_key: str = "pixels"
) -> TensorDictBase:
    """An episode's transitions as a ``TensorDict`` with batch size ``[T - 1]``.

    Row ``t`` is the transition from frame ``t`` to frame ``t + 1``:

    - ``pixels`` and ``("next", "pixels")``: ``(C, H, W)`` uint8 frames; further
      cameras are ``pixels_<name>``.
    - each of ``episode.observations`` under its own name, at the root and
      under ``"next"``.
    - ``action``: int64 for integer actions, float32 otherwise (absent for
      video without actions).
    - ``("next", "reward")`` (absent when the episode has none) and
      ``("next", "terminated" | "truncated" | "done")``, each ``(1,)``.
    - ``episode``: ``episode_id``, the trajectory a slice sampler groups by.
    """
    steps = episode.num_transitions
    if steps < 1:
        raise ValueError("An episode needs at least two frames to hold a transition.")
    root: dict[str, Any] = {}
    after: dict[str, Any] = {}

    def both(key: str, values: torch.Tensor) -> None:
        if key in _RESERVED or key in root:
            raise ValueError(f"The observation name {key!r} is taken in a TensorDict.")
        root[key], after[key] = values[:-1], values[1:]

    def images(frames: np.ndarray) -> torch.Tensor:
        return torch.from_numpy(np.ascontiguousarray(frames)).permute(0, 3, 1, 2)

    both(pixels_key, images(episode.frames))
    for name, frames in episode.cameras.items():
        both(f"{pixels_key}_{name}", images(frames))
    for name, values in episode.observations.items():
        tensor = torch.from_numpy(np.ascontiguousarray(values))
        both(name, tensor.float() if tensor.is_floating_point() else tensor)
    if episode.actions is not None:
        actions = torch.from_numpy(np.ascontiguousarray(episode.actions))
        if actions.is_floating_point():
            root["action"] = actions.float()
        else:
            root["action"] = actions.long()
    if episode.rewards is not None:
        after["reward"] = torch.from_numpy(episode.rewards).float().reshape(steps, 1)

    def flags(values: Optional[np.ndarray]) -> torch.Tensor:
        if values is None:
            return torch.zeros(steps, 1, dtype=torch.bool)
        return torch.from_numpy(values).reshape(steps, 1)

    after["terminated"] = flags(episode.terminated)
    after["truncated"] = flags(episode.truncated)
    after["done"] = after["terminated"] | after["truncated"]
    root["episode"] = torch.full((steps,), int(episode_id), dtype=torch.int64)
    return TensorDict({**root, "next": after}, batch_size=[steps])


def tensordict_to_episode(
    data: TensorDictBase, *, pixels_key: str = "pixels", language: Optional[str] = None
) -> Episode:
    """One trajectory (batch size ``[T - 1]``) as an :class:`Episode`.

    The inverse of :func:`episode_to_tensordict`. Frames may be uint8 or float
    in ``[0, 1]``, channel-first. Keys that are at the root and under
    ``"next"`` become cameras (``pixels_<name>``) or observations; others
    (a policy's ``logits``, a collector's bookkeeping) are left out.
    """
    if data.batch_dims != 1:
        raise ValueError(
            f"Expected one trajectory with batch size [T - 1], got {data.batch_size}; "
            "use tensordict_to_episodes for a collector's batch."
        )
    after = data["next"]

    def series(key: str) -> np.ndarray:
        values = torch.cat([data[key], after[key][-1:]]).detach().cpu()
        return values.numpy()

    def images(key: str) -> np.ndarray:
        values = torch.cat([data[key], after[key][-1:]]).detach().cpu()
        if values.is_floating_point():
            values = (values.clamp(0, 1) * 255.0).round().to(torch.uint8)
        return values.permute(0, 2, 3, 1).numpy()

    def column(key: str) -> Optional[np.ndarray]:
        if key not in after.keys():
            return None
        return after[key].detach().cpu().reshape(-1).numpy()

    cameras: dict[str, np.ndarray] = {}
    observations: dict[str, np.ndarray] = {}
    for key in data.keys():
        if key in _RESERVED or key == pixels_key or key not in after.keys():
            continue
        if isinstance(data.get(key), TensorDictBase):
            continue
        if key.startswith(f"{pixels_key}_"):
            cameras[key[len(pixels_key) + 1 :]] = images(key)
        else:
            observations[key] = series(key)
    actions = None
    if "action" in data.keys():
        actions = data["action"].detach().cpu().numpy()
    return Episode(
        frames=images(pixels_key),
        actions=actions,
        rewards=column("reward"),
        terminated=column("terminated"),
        truncated=column("truncated"),
        cameras=cameras,
        observations=observations,
        language=language,
    )


def tensordict_to_episodes(
    data: TensorDictBase, *, pixels_key: str = "pixels", language: Optional[str] = None
) -> list[Episode]:
    """Split a batch of transitions into episodes.

    ``data`` is what a TorchRL collector or replay storage holds: batch size
    ``[T]`` (one environment, or stacked trajectories) or ``[B, T]`` (``B``
    environments). A new episode starts after every ``("next", "done")``, and
    wherever ``episode`` or ``("collector", "traj_ids")`` changes. What is
    left at the end of a row (an episode the collector was still in) is kept
    as an episode that neither terminated nor was truncated.
    """
    if data.batch_dims == 1:
        rows = [data]
    elif data.batch_dims == 2:
        rows = list(data.unbind(0))
    else:
        raise ValueError(f"Expected batch size [T] or [B, T], got {data.batch_size}.")
    episodes: list[Episode] = []
    for row in rows:
        steps = row.batch_size[0]
        cut = torch.zeros(steps, dtype=torch.bool)
        if "done" in row["next"].keys():
            cut |= row["next", "done"].reshape(steps).cpu()
        for key in ("episode", ("collector", "traj_ids")):
            if key in row.keys(True):
                ids = row[key].reshape(steps).cpu()
                cut[:-1] |= ids[1:] != ids[:-1]
        cut[-1] = True
        start = 0
        for end in torch.nonzero(cut).reshape(-1).tolist():
            episodes.append(
                tensordict_to_episode(
                    row[start : end + 1], pixels_key=pixels_key, language=language
                )
            )
            start = end + 1
    return episodes


def episodes_to_replay_buffer(
    episodes: Iterable[Episode],
    *,
    slice_len: Optional[int] = None,
    batch_size: Optional[int] = None,
    storage: Any = None,
    pixels_key: str = "pixels",
    **kwargs: Any,
) -> TensorDictReplayBuffer:
    """A TorchRL replay buffer holding every transition of ``episodes``.

    Args:
        episodes: An :class:`~simulusion.data.folder.EpisodeFolder`, a
            :class:`~simulusion.data.lerobot.LeRobotEpisodes`, a list.
        slice_len: Sample slices of this many consecutive steps of one episode
            (what sequence models and world models train on); ``batch_size``
            must then be a multiple of it. ``None`` samples single transitions.
        batch_size: Transitions per ``buffer.sample()``.
        storage: A TorchRL storage; a ``LazyTensorStorage`` (in memory) by
            default. Pass ``LazyMemmapStorage(n)`` for data larger than memory.
        kwargs: Further ``TensorDictReplayBuffer`` arguments.
    """
    parts = [
        episode_to_tensordict(episode, episode_id=index, pixels_key=pixels_key)
        for index, episode in enumerate(episodes)
        if episode.num_transitions >= 1
    ]
    if not parts:
        raise ValueError("There are no transitions in these episodes.")
    data = torch.cat(parts)
    if storage is None:
        storage = LazyTensorStorage(len(data))
    if slice_len is None:
        sampler: Any = RandomSampler()
    else:
        sampler = SliceSampler(
            slice_len=slice_len, traj_key="episode", strict_length=True
        )
    buffer = TensorDictReplayBuffer(
        storage=storage, sampler=sampler, batch_size=batch_size, **kwargs
    )
    buffer.extend(data)
    return buffer


# -------------------------------------------------------------- environments


def _done_spec(shape: tuple[int, ...]) -> Composite:
    def flag() -> Categorical:
        return Categorical(2, shape=(*shape, 1), dtype=torch.bool)

    return Composite(done=flag(), terminated=flag(), truncated=flag(), shape=shape)


def _action_spec(space: gym.Space, shape: tuple[int, ...]) -> Any:
    if isinstance(space, gym.spaces.Discrete):
        return Categorical(int(space.n), shape=shape, dtype=torch.int64)
    if isinstance(space, gym.spaces.Box):
        full = (*shape, *space.shape)
        if np.isfinite(space.low).all() and np.isfinite(space.high).all():
            return Bounded(
                low=torch.as_tensor(space.low, dtype=torch.float32).expand(full),
                high=torch.as_tensor(space.high, dtype=torch.float32).expand(full),
                shape=full,
                dtype=torch.float32,
            )
        return Unbounded(shape=full, dtype=torch.float32)
    raise TypeError(f"No TorchRL spec for the action space {space!r}.")


def _discrete_actions(env: Any) -> Optional[int]:
    """How many discrete actions ``env`` has, or ``None`` if they are continuous.

    The library's discrete environments show their actions as a one-hot
    ``Box`` and take an index as well.
    """
    from simulusion.envs._spaces import OneHotActionSpace

    space = env.action_space
    if isinstance(space, gym.spaces.Discrete):
        return int(space.n)
    if isinstance(space, OneHotActionSpace):
        return int(space.shape[0])
    count = getattr(env, "_discrete_n", None)
    return None if count is None else int(count)


class TorchRLEnv(EnvBase):
    """A Simulusion environment as a TorchRL ``EnvBase``; see :func:`to_torchrl_env`."""

    def __init__(self, env: Any, *, device: Union[str, torch.device] = "cpu") -> None:
        super().__init__(device=device, batch_size=[])
        self.env = env
        space = env.observation_space
        image = space["image"] if isinstance(space, gym.spaces.Dict) else space
        specs: dict[str, Any] = {
            "pixels": Bounded(0, 255, shape=tuple(image.shape or ()), dtype=torch.uint8)
        }
        self._has_state = isinstance(space, gym.spaces.Dict) and "state" in space.spaces
        if self._has_state:
            specs["state"] = Unbounded(
                shape=tuple(space["state"].shape), dtype=torch.float32
            )
        self.observation_spec = Composite(**specs)
        self._discrete = _discrete_actions(env)
        if self._discrete is not None:
            self.action_spec = Categorical(self._discrete, shape=(), dtype=torch.int64)
        else:
            self.action_spec = _action_spec(env.action_space, ())
        self.reward_spec = Unbounded(shape=(1,), dtype=torch.float32)
        self.done_spec = _done_spec(())
        self._seed: Optional[int] = None

    def _observation(self, obs: Any) -> dict[str, torch.Tensor]:
        image = obs["image"] if isinstance(obs, dict) else obs
        out = {"pixels": torch.as_tensor(np.asarray(image), dtype=torch.uint8)}
        if self._has_state:
            out["state"] = torch.as_tensor(
                np.asarray(obs["state"]), dtype=torch.float32
            )
        return out

    def _reset(
        self, tensordict: Optional[TensorDictBase] = None, **kwargs: Any
    ) -> TensorDictBase:
        seed, self._seed = self._seed, None
        obs = self.env.reset() if seed is None else self.env.reset(seed=seed)
        if isinstance(obs, tuple):  # a Gymnasium-style (obs, info)
            obs = obs[0]
        return TensorDict(
            {
                **self._observation(obs),
                "done": torch.zeros(1, dtype=torch.bool),
                "terminated": torch.zeros(1, dtype=torch.bool),
                "truncated": torch.zeros(1, dtype=torch.bool),
            },
            batch_size=[],
            device=self.device,
        )

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        action = tensordict["action"].detach().cpu().numpy()
        if self._discrete is not None:
            action = int(action)
        obs, reward, done, info = self.env.step(action)
        truncated = bool(info.get("truncated", False))
        terminated = bool(info.get("terminated", done and not truncated))
        return TensorDict(
            {
                **self._observation(obs),
                "reward": torch.tensor([float(reward)], dtype=torch.float32),
                "done": torch.tensor([bool(done)]),
                "terminated": torch.tensor([terminated]),
                "truncated": torch.tensor([truncated]),
            },
            batch_size=[],
            device=self.device,
        )

    def _set_seed(self, seed: Optional[int]) -> None:
        self._seed = seed

    def close(self, **kwargs: Any) -> None:
        close = getattr(self.env, "close", None)
        if callable(close):
            close()
        super().close(**kwargs)


def to_torchrl_env(env: Any, *, device: Union[str, torch.device] = "cpu") -> TorchRLEnv:
    """Wrap an environment from :func:`simulusion.make_env` for TorchRL.

    The environment's ``image`` becomes ``pixels`` (``(C, H, W)`` uint8) and
    its ``state``, when it has one, stays ``state``; ``terminated`` and
    ``truncated`` come from the step's ``info``. Discrete actions, which the
    library's environments show as one-hot vectors, are a ``Categorical`` spec:
    the policy gives an index. Gymnasium environments
    (:class:`~simulusion.envs.dream.DreamEnv` among them) need no wrapper of
    ours: use ``torchrl.envs.GymWrapper``.
    """
    return TorchRLEnv(env, device=device)


class DreamTorchRLEnv(EnvBase):
    """Many dreams of one world model as a batched TorchRL environment.

    The TorchRL counterpart of :class:`~simulusion.envs.dream.DreamVectorEnv`:
    batch size ``[num_envs]``, one batched model call per step. Each dream
    starts from a random real clip of ``starts``; ``pixels`` is the model's
    decoded frame, ``(C, H, W)`` uint8; rewards and ``terminated`` come from
    the model's heads (or ``reward_fn``), ``truncated`` from
    ``max_episode_steps``. Finished dreams are restarted by whoever steps the
    environment, as TorchRL's collectors and ``rollout`` do, through a partial
    ``reset``.

    Args:
        world_model: A :class:`~simulusion.world_model.WorldModel`, a model
            :func:`~simulusion.world_model.as_world_model` can wrap, or the
            path of a saved one.
        starts: Episodes to start from: a folder in Simulusion's format, or
            episodes in memory.
        num_envs: How many dreams run side by side.
        context: Real frames each dream starts from; the model's context
            window by default.
        max_episode_steps: Cut a dream off (``truncated``) after this many
            steps.
        reward_fn: ``reward_fn(frames, actions) -> (num_envs,)`` rewards from
            the ``(B, H, W, C)`` uint8 frames; required for a model without a
            reward head.
        model_device: Device to load the model on, when given as a path.
        device: Device of the environment's tensors.
        seed: Seed of the starts and of the model's sampling.
    """

    def __init__(
        self,
        world_model: Any,
        starts: Any,
        num_envs: int,
        *,
        context: Optional[int] = None,
        max_episode_steps: Optional[int] = None,
        reward_fn: Any = None,
        model_device: Optional[Union[str, torch.device]] = None,
        device: Union[str, torch.device] = "cpu",
        seed: Optional[int] = None,
    ) -> None:
        from simulusion.envs.dream import _Dreams

        if num_envs < 1:
            raise ValueError("num_envs must be at least 1.")
        super().__init__(device=device, batch_size=[num_envs])
        self._dreams = _Dreams(
            world_model,
            starts,
            context=context,
            reward_fn=reward_fn,
            device=model_device,
        )
        self.world_model = self._dreams.model
        self.num_envs = num_envs
        self.max_episode_steps = max_episode_steps
        height, width, channels = self._dreams.observation_space.shape
        shape = (num_envs,)
        self.observation_spec = Composite(
            pixels=Bounded(
                0, 255, shape=(num_envs, channels, height, width), dtype=torch.uint8
            ),
            shape=shape,
        )
        self.action_spec = _action_spec(self._dreams.action_space, shape)
        self.reward_spec = Unbounded(shape=(num_envs, 1), dtype=torch.float32)
        self.done_spec = _done_spec(shape)
        self._state: Any = None
        self._pixels = torch.zeros(num_envs, channels, height, width, dtype=torch.uint8)
        self._elapsed = torch.zeros(num_envs, dtype=torch.int64)
        self._set_seed(seed)

    def _set_seed(self, seed: Optional[int]) -> None:
        self._rng = np.random.default_rng(seed)
        self._dreams.seed(int(self._rng.integers(2**63 - 1)))

    def _reset(
        self, tensordict: Optional[TensorDictBase] = None, **kwargs: Any
    ) -> TensorDictBase:
        from simulusion.envs.dream import _merge

        rows: np.ndarray = np.arange(self.num_envs)
        if tensordict is not None and "_reset" in tensordict.keys():
            mask = tensordict["_reset"].reshape(self.num_envs).cpu().numpy()
            rows = np.flatnonzero(mask)
        if self._state is None or rows.size == self.num_envs:
            self._state, frames, _ = self._dreams.begin(self._rng, self.num_envs)
            rows = np.arange(self.num_envs)
        elif rows.size:
            fresh, frames, _ = self._dreams.begin(self._rng, rows.size)
            self._state = _merge(self._state, [(rows, fresh)])
        if rows.size:
            self._pixels[rows] = torch.from_numpy(frames).permute(0, 3, 1, 2)
            self._elapsed[rows] = 0
        return self._output(
            torch.zeros(self.num_envs, 1, dtype=torch.bool),
            torch.zeros(self.num_envs, 1, dtype=torch.bool),
        )

    def _step(self, tensordict: TensorDictBase) -> TensorDictBase:
        if self._state is None:
            raise RuntimeError("Call reset() before step().")
        actions = tensordict["action"].detach().cpu().numpy()
        self._state, frames, rewards, ended = self._dreams.advance(self._state, actions)
        self._pixels = torch.from_numpy(frames).permute(0, 3, 1, 2)
        self._elapsed += 1
        terminated = torch.from_numpy(ended).reshape(self.num_envs, 1)
        truncated = torch.zeros_like(terminated)
        if self.max_episode_steps is not None:
            over = (self._elapsed >= self.max_episode_steps).reshape(self.num_envs, 1)
            truncated = over & ~terminated
        out = self._output(terminated, truncated)
        out["reward"] = (
            torch.from_numpy(rewards).reshape(self.num_envs, 1).to(self.device)
        )
        return out

    def _output(
        self, terminated: torch.Tensor, truncated: torch.Tensor
    ) -> TensorDictBase:
        return TensorDict(
            {
                "pixels": self._pixels.clone(),
                "done": terminated | truncated,
                "terminated": terminated,
                "truncated": truncated,
            },
            batch_size=[self.num_envs],
            device=self.device,
        )


__all__ = [
    "DreamTorchRLEnv",
    "TorchRLEnv",
    "episode_to_tensordict",
    "episodes_to_replay_buffer",
    "tensordict_to_episode",
    "tensordict_to_episodes",
    "to_torchrl_env",
]
