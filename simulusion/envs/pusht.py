"""Push-T: push a T-shaped block into a goal pose with a round pusher.

The task of Chi et al. (2023, Diffusion Policy), as used for goal-reaching by
DINO-WM (Zhou et al., 2025) and LeWorldModel (Maes et al., 2026): a disc
(the agent) pushes a T-shaped block on a 512 x 512 table, seen from above.
This is Simulusion's own implementation on the 2D physics engine pymunk, with
the physics, success rule and colours of DINO-WM's code.

* The agent is a kinematic disc of radius 15: it pushes the block and nothing
  slows it down, not even the walls, so a hard push can force the block
  through one. An action is a target point; a PD
  controller (``kp``, ``kv``) drives the disc toward it. Physics runs at
  ``sim_hz`` (100) and one action lasts ``1 / control_hz`` (10 Hz).
  ``action_mode="relative"`` makes actions offsets from the agent's position
  instead, as in DINO-WM and LeWorldModel. Offsets are in table pixels; those
  papers' datasets and environments divide them by 100.
* The block is a T (a 120 x 30 bar over a 30 x 90 stem). It slides without
  inertia: its velocity is dropped at every physics step, so it moves only
  while it is pushed. Contacts are frictionless.
* For goal-reaching, success needs both the block and the agent at the goal:
  the distance between the two ``(agent x, agent y, block x, block y)``
  vectors below ``pos_tol`` pixels and the block's angle within ``angle_tol``
  radians. Without a ``goal_state`` option the goal is the block on the fixed
  light-green T, agent anywhere, by the same tolerances (the original task
  scores the overlap of the two T shapes instead).

The light-green T is always drawn at the centre: in goal-reaching it is a
fixed visual reference, not the goal (DINO-WM, App. A.1).

State (10 values): agent ``x, y``, block ``x, y, angle``, agent velocity
``vx, vy``, block velocity ``vx, vy`` and angular velocity. The block's
position is its reference point, the middle of the bar's top edge. DINO-WM's
logged states are the first seven values; the block's velocity only carries over
to the next physics step, so zeros are a good substitute for the rest.

Needs ``pip install simulusion[pusht]`` (pymunk).
"""

from __future__ import annotations

import math
from typing import Any, Optional

import numpy as np

from simulusion.envs.brax_env import _require_module
from simulusion.envs.goal import GoalEnv

#: Side of the table, in pixels of the native 512 x 512 frame.
TABLE = 512.0
#: Pose ``(x, y, angle)`` of the fixed T drawn on the table.
ANCHOR_POSE = (256.0, 256.0, math.pi / 4)

_AGENT_RADIUS = 15.0
# The T in its own frame: a bar over a stem, origin at the top edge's middle.
_BAR = ((-60.0, 0.0), (60.0, 0.0), (60.0, 30.0), (-60.0, 30.0))
_STEM = ((-15.0, 30.0), (15.0, 30.0), (15.0, 120.0), (-15.0, 120.0))
# The original's values. Both parts count the bar's moment about the T's origin.
_BLOCK_MASS = 1.0
_BLOCK_MOMENT = 3000.0
_BLOCK_COG = (0.0, 45.0)
_WALLS = (
    ((5, 506), (5, 5)),
    ((5, 5), (506, 5)),
    ((506, 5), (506, 506)),
    ((5, 506), (506, 506)),
)
# Turns the block's angle error into a length for goal_distance: the T's
# half-extent, so a rotation counts like the distance its tip moves.
_ANGLE_SCALE = 60.0

_ANCHOR_COLOR = (144, 238, 144)
_WALL_COLOR = (211, 211, 211)
# Outlines, and the 1.2 times lighter insides.
_AGENT_COLOR, _AGENT_FILL = (65, 105, 225), (78, 126, 255)
_BLOCK_COLOR, _BLOCK_FILL = (119, 136, 153), (143, 163, 184)


def _require_pymunk() -> Any:
    return _require_module(
        "pymunk",
        "Install it with `pip install simulusion[pusht]` or `pip install pymunk`.",
    )


def _wrap(angle: float) -> float:
    return (angle + math.pi) % (2 * math.pi) - math.pi


def block_center(state: Any) -> np.ndarray:
    """The block's centre of mass ``(x, y)`` in ``state``."""
    x, y, angle = (float(v) for v in np.asarray(state)[2:5])
    u, v = _BLOCK_COG
    c, s = math.cos(angle), math.sin(angle)
    return np.array([x + c * u - s * v, y + s * u + c * v])


class PushTEnv(GoalEnv):
    """Push a T-shaped block to a goal pose.

    Args:
        size: Frame size in pixels (DINO-WM and LeWM use 224).
        action_mode: ``"absolute"``: an action is the target point in table
            pixels, ``[0, 512]``; ``"relative"``: an offset from the agent of
            at most ``max_offset`` per axis. The controller is critically
            damped, so in one step the agent covers only part of the way to
            its target (about a quarter of a fresh offset).
        max_offset: Largest relative action per axis (100, as in LeWM).
        control_hz: Actions per second (10).
        sim_hz: Physics steps per second (100).
        kp: PD gain on the position error.
        kv: PD gain on the velocity.
        pos_tol: Tolerance for success on the agent's and block's positions
            together, in pixels (20).
        angle_tol: Block angle tolerance for success, in radians (pi/9).
        max_episode_steps: Steps per episode.
        terminate_on_success: End the episode once the goal is reached.
        seed: Seed of the random start.
    """

    state_dim = 10

    def __init__(
        self,
        *,
        size: int = 224,
        action_mode: str = "absolute",
        max_offset: float = 100.0,
        control_hz: float = 10.0,
        sim_hz: float = 100.0,
        kp: float = 100.0,
        kv: float = 20.0,
        pos_tol: float = 20.0,
        angle_tol: float = math.pi / 9,
        max_episode_steps: Optional[int] = 300,
        terminate_on_success: bool = False,
        seed: Optional[int] = None,
    ) -> None:
        super().__init__(
            size=size,
            max_episode_steps=max_episode_steps,
            terminate_on_success=terminate_on_success,
            seed=seed,
        )
        if action_mode not in ("absolute", "relative"):
            raise ValueError("action_mode must be 'absolute' or 'relative'.")
        self.action_mode = action_mode
        self.max_offset = float(max_offset)
        self.substeps = max(1, int(round(sim_hz / control_hz)))
        self.dt = 1.0 / float(sim_hz)
        self.kp, self.kv = float(kp), float(kv)
        self.pos_tol = float(pos_tol)
        self.angle_tol = float(angle_tol)
        #: Whether success also needs the agent at the goal (dataset goals).
        self.check_agent = True
        self._build_space()
        from simulusion.utils.gym_compat import gym

        if action_mode == "absolute":
            self._action_space = gym.spaces.Box(0.0, TABLE, (2,), dtype=np.float32)
        else:
            self._action_space = gym.spaces.Box(
                -self.max_offset, self.max_offset, (2,), dtype=np.float32
            )

    @property
    def action_space(self) -> Any:
        return self._action_space

    # ---------------------------------------------------------------- physics

    def _build_space(self) -> None:
        pymunk = _require_pymunk()
        space = pymunk.Space()
        space.gravity = (0.0, 0.0)
        space.damping = 0.0
        for a, b in _WALLS:
            space.add(pymunk.Segment(space.static_body, a, b, 2.0))
        agent = pymunk.Body(body_type=pymunk.Body.KINEMATIC)
        space.add(agent, pymunk.Circle(agent, _AGENT_RADIUS))
        block = pymunk.Body(_BLOCK_MASS, _BLOCK_MOMENT)
        block.center_of_gravity = _BLOCK_COG
        space.add(block, pymunk.Poly(block, _BAR), pymunk.Poly(block, _STEM))
        self._space, self._agent, self._block = space, agent, block

    def _apply_action(self, action: np.ndarray) -> None:
        agent = self._agent
        target = np.asarray(action, np.float64)
        if self.action_mode == "relative":
            target = np.array(agent.position) + target
        for _ in range(self.substeps):
            vel = np.array(agent.velocity)
            acc = self.kp * (target - np.array(agent.position)) - self.kv * vel
            agent.velocity = tuple(vel + acc * self.dt)
            self._space.step(self.dt)

    # ------------------------------------------------------------- GoalEnv API

    def reset(
        self, seed: Optional[int] = None, options: Optional[Any] = None
    ) -> dict[str, np.ndarray]:
        self.check_agent = options is not None and options.get("goal_state") is not None
        return super().reset(seed=seed, options=options)

    def _reset_random(self) -> None:
        rng = self.np_random
        agent: np.ndarray = np.zeros(2)
        block: np.ndarray = np.zeros(2)
        for _ in range(1000):
            agent = rng.uniform(50.0, 450.0, 2)
            block = rng.uniform(100.0, 400.0, 2)
            if np.linalg.norm(agent - block) > 120.0:
                break
        angle = rng.uniform(-math.pi, math.pi)
        self._set_state(np.array([*agent, *block, angle, 0, 0, 0, 0, 0], np.float64))

    def _sample_goal(self) -> np.ndarray:
        state = self._get_state()
        state[2:5] = ANCHOR_POSE
        state[5:] = 0.0
        return state

    def _get_state(self) -> np.ndarray:
        a, b = self._agent, self._block
        return np.array(
            [
                a.position.x,
                a.position.y,
                b.position.x,
                b.position.y,
                _wrap(b.angle),
                a.velocity.x,
                a.velocity.y,
                b.velocity.x,
                b.velocity.y,
                b.angular_velocity,
            ],
            np.float64,
        )

    def _set_state(self, state: np.ndarray) -> None:
        s = np.asarray(state, np.float64)
        # A new space: the old one remembers its last contacts, which would
        # make what happens next depend on what happened before.
        self._build_space()
        self._agent.position = (s[0], s[1])
        self._agent.velocity = (s[5], s[6])
        # pymunk turns a body about its centre of mass, which moves its
        # origin: set the angle first, then the position.
        self._block.angle = float(s[4])
        self._block.position = (s[2], s[3])
        self._block.velocity = (s[7], s[8])
        self._block.angular_velocity = float(s[9])
        self._space.reindex_shapes_for_body(self._agent)
        self._space.reindex_shapes_for_body(self._block)

    def errors(self, state: Any, goal: Any) -> tuple[float, float, float]:
        """Agent position, block position and block angle errors."""
        s, g = np.asarray(state, np.float64), np.asarray(goal, np.float64)
        return (
            float(np.linalg.norm(s[:2] - g[:2])),
            float(np.linalg.norm(s[2:4] - g[2:4])),
            abs(_wrap(float(s[4] - g[4]))),
        )

    def goal_distance(self, state: Any, goal: Any) -> float:
        """Block position error plus its angle error as an arc, plus the agent's error."""
        agent, block, angle = self.errors(state, goal)
        return block + _ANGLE_SCALE * angle + (agent if self.check_agent else 0.0)

    def is_success(self, state: Any, goal: Any) -> bool:
        agent, block, angle = self.errors(state, goal)
        pos = math.hypot(agent, block) if self.check_agent else block
        return pos < self.pos_tol and angle < self.angle_tol

    # ---------------------------------------------------------------- drawing

    def render_state(self, state: Any) -> np.ndarray:
        """The frame of ``state``. Only draws: the physics is not touched."""
        return self._draw(self._check_state(state))

    def _render(self) -> np.ndarray:
        return self._draw(self._get_state())

    def _draw(self, state: np.ndarray) -> np.ndarray:
        from PIL import Image, ImageDraw

        # Drawn at the table's own size in whole pixels, then scaled down.
        img = Image.new("RGB", (int(TABLE), int(TABLE)), (255, 255, 255))
        draw = ImageDraw.Draw(img)

        def poly(pose: Any, pts: Any) -> list[tuple[int, int]]:
            x, y, a = pose
            c, s = math.cos(a), math.sin(a)
            return [
                (round(x + c * u - s * v), round(y + s * u + c * v)) for u, v in pts
            ]

        def disc(x: float, y: float, r: int, fill: tuple[int, int, int]) -> None:
            x, y = round(x), round(y)
            draw.ellipse((x - r, y - r, x + r - 1, y + r - 1), fill=fill)

        def edge(a: Any, b: Any, fill: tuple[int, int, int]) -> None:
            draw.line((*a, *b), fill=fill, width=5)
            for x, y in (a, b):
                disc(x, y, 2, fill)

        for part in (_BAR, _STEM):
            draw.polygon(poly(ANCHOR_POSE, part), fill=_ANCHOR_COLOR)
        for a, b in _WALLS:
            edge(a, b, _WALL_COLOR)
        for part in (_BAR, _STEM):
            corners = poly(state[2:5], part)
            draw.polygon(corners, fill=_BLOCK_FILL)
            for a, b in zip(corners, corners[1:] + corners[:1]):
                edge(a, b, _BLOCK_COLOR)
        disc(state[0], state[1], 15, _AGENT_COLOR)
        disc(state[0], state[1], 11, _AGENT_FILL)
        return _resize_linear(np.asarray(img, np.float32), self.size)


def _resize_linear(img: np.ndarray, size: int) -> np.ndarray:
    """Bilinear resize without anti-aliasing: OpenCV's default, as the original uses."""
    n = img.shape[0]
    pos = np.clip((np.arange(size) + 0.5) * n / size - 0.5, 0.0, n - 1.0)
    low = np.minimum(pos.astype(np.int64), n - 2)
    frac = (pos - low).astype(np.float32)
    rows = img[low] * (1 - frac)[:, None, None] + img[low + 1] * frac[:, None, None]
    out = rows[:, low] * (1 - frac)[:, None] + rows[:, low + 1] * frac[:, None]
    return np.round(out).astype(np.uint8)


def make_pusht_env(env_id: str = "pusht", **kwargs: Any) -> PushTEnv:
    """Create Push-T, e.g. ``make_pusht_env(size=224, seed=0)``."""
    return PushTEnv(**kwargs)


__all__ = ["ANCHOR_POSE", "TABLE", "PushTEnv", "block_center", "make_pusht_env"]
