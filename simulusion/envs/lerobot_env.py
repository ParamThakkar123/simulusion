"""LeRobot's simulation environments: PushT, ALOHA and xArm.

`LeRobot`_ evaluates its policies in three Gymnasium packages, each matching
datasets on the Hugging Face Hub: ``gym-pusht`` (``lerobot/pusht``),
``gym-aloha`` (``lerobot/aloha_sim_*``) and ``gym-xarm``
(``lerobot/xarm_lift_medium``). :func:`make_lerobot_env` builds one behind
Simulusion's image-environment interface, so a world model or policy trained
on the dataset (:class:`~simulusion.data.lerobot.LeRobotEpisodes`) runs in the
environment the data came from:

.. code-block:: python

    import simulusion

    env = simulusion.make_env("pusht", backend="lerobot", size=(96, 96))
    obs = env.reset()                 # {"image": (3, 96, 96) uint8, "state": (2,)}
    obs, reward, done, info = env.step(env.action_space.sample())
    info["is_success"]                # the task's own success flag

``image`` is the environment's camera (``camera=`` picks one where there are
several, as on ALOHA) and ``state`` its ``agent_pos``, the robot's own
position: what LeRobot datasets call ``observation.image(s)`` and
``observation.state``. Actions keep the environment's own bounds, the ones
the dataset's ``action`` was recorded in.

Each package is installed on its own (``pip install gym-pusht``). ``gym-aloha``
and ``gym-xarm`` pin MuJoCo 2.3.7, older than the ``mujoco`` extra's, so they
need an environment of their own.

.. _LeRobot: https://github.com/huggingface/lerobot
"""

from __future__ import annotations

import importlib
from typing import Any, Optional

import gymnasium as gym
import numpy as np

from simulusion.envs._observations import add_optional_state_space
from simulusion.envs.gym_env import GymImageEnv

#: Short name -> (package to import, Gymnasium id). The import registers the id.
LEROBOT_ENVS: dict[str, tuple[str, str]] = {
    "pusht": ("gym_pusht", "gym_pusht/PushT-v0"),
    "aloha": ("gym_aloha", "gym_aloha/AlohaInsertion-v0"),
    "aloha-insertion": ("gym_aloha", "gym_aloha/AlohaInsertion-v0"),
    "aloha-transfer-cube": ("gym_aloha", "gym_aloha/AlohaTransferCube-v0"),
    "xarm": ("gym_xarm", "gym_xarm/XarmLift-v0"),
    "xarm-lift": ("gym_xarm", "gym_xarm/XarmLift-v0"),
}


def list_lerobot_envs() -> list[str]:
    """The short names :func:`make_lerobot_env` accepts."""
    return sorted(LEROBOT_ENVS)


def _resolve(env_id: str) -> tuple[str, str]:
    name = env_id.strip().lower().replace("_", "-")
    if name in LEROBOT_ENVS:
        return LEROBOT_ENVS[name]
    if "/" in env_id:  # a full id, such as "gym_pusht/PushT-v0"
        return env_id.split("/", 1)[0], env_id
    raise ValueError(
        f"Unknown LeRobot environment {env_id!r}: use one of "
        f"{', '.join(list_lerobot_envs())}, or a full Gymnasium id such as "
        "'gym_pusht/PushT-v0'."
    )


class LeRobotEnv(GymImageEnv):
    """A LeRobot Gymnasium environment as an image environment.

    See :func:`make_lerobot_env` for the arguments. ``camera`` names the view
    used as ``image`` when ``pixels`` holds several; the first in name order
    otherwise.
    """

    def __init__(
        self,
        env: Any,
        *,
        seed: int = 0,
        size: tuple[int, int] = (64, 64),
        camera: Optional[str] = None,
        include_state: bool = True,
    ) -> None:
        self._camera = camera
        super().__init__(env, seed=seed, size=size, include_state=False)
        space = getattr(self._env, "observation_space", None)
        agent = (
            space.spaces.get("agent_pos")
            if isinstance(space, gym.spaces.Dict)
            else None
        )
        if include_state and agent is not None:
            self._state_space = gym.spaces.Box(
                low=-np.inf, high=np.inf, shape=agent.shape, dtype=np.float32
            )
            self._observation_space = add_optional_state_space(
                self._observation_space["image"], state_space=self._state_space
            )

    @property
    def cameras(self) -> list[str]:
        """The names of the environment's views, when ``pixels`` holds several."""
        space = getattr(self._env, "observation_space", None)
        pixels = (
            space.spaces.get("pixels") if isinstance(space, gym.spaces.Dict) else None
        )
        return sorted(pixels.spaces) if isinstance(pixels, gym.spaces.Dict) else []

    def _obs_to_hwc_image(self, obs: Any) -> np.ndarray | None:
        if isinstance(obs, dict) and isinstance(obs.get("pixels"), dict):
            views = obs["pixels"]
            name = self._camera if self._camera is not None else sorted(views)[0]
            if name not in views:
                raise KeyError(
                    f"No camera {name!r}; the environment has: {', '.join(sorted(views))}"
                )
            obs = views[name]
        return super()._obs_to_hwc_image(obs)

    def _build_observation(self, raw_obs: Any, image: np.ndarray) -> dict[str, Any]:
        observation: dict[str, Any] = {"image": image}
        if self._state_space is not None:
            observation["state"] = np.asarray(raw_obs["agent_pos"], dtype=np.float32)
        return observation


def make_lerobot_env(
    env: str,
    *,
    seed: int = 0,
    size: tuple[int, int] = (64, 64),
    camera: Optional[str] = None,
    obs_type: str = "pixels_agent_pos",
    include_state: bool = True,
    render_mode: str = "rgb_array",
    gym_kwargs: dict[str, Any] | None = None,
    **kwargs: Any,
) -> LeRobotEnv:
    """Create one of LeRobot's simulation environments.

    Args:
        env: ``"pusht"``, ``"aloha"`` (insertion), ``"aloha-transfer-cube"``
            or ``"xarm"`` (see :func:`list_lerobot_envs`), or a full Gymnasium
            id such as ``"gym_pusht/PushT-v0"``.
        seed: Seed of the first reset.
        size: ``(height, width)`` of the ``image`` observation.
        camera: The view to use where the environment has several.
        obs_type: The package's observation type. The default,
            ``"pixels_agent_pos"``, gives the camera and the robot's position;
            ``"pixels"`` gives the camera alone.
        include_state: Add ``agent_pos`` to observations as ``state``.
        render_mode: Passed to ``gymnasium.make``.
        gym_kwargs: Further ``gymnasium.make`` arguments (``max_episode_steps``,
            ``task`` ...); ``kwargs`` are added to them.
    """
    package, gym_id = _resolve(env)
    try:
        importlib.import_module(package)
    except ImportError as exc:
        raise ImportError(
            f"{gym_id} needs the {package} package: pip install "
            f"{package.replace('_', '-')}"
        ) from exc
    options = {**(gym_kwargs or {}), **kwargs}
    native = gym.make(gym_id, obs_type=obs_type, render_mode=render_mode, **options)
    return LeRobotEnv(
        native, seed=seed, size=size, camera=camera, include_state=include_state
    )


__all__ = ["LEROBOT_ENVS", "LeRobotEnv", "list_lerobot_envs", "make_lerobot_env"]
