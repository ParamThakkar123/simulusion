"""Act through any world model by planning in it.

A :class:`~simulusion.world_model.WorldModel` with a reward head is enough
to choose actions: imagine many action sequences, score them by predicted
return, keep the best. :class:`CEMPlanner` does that with the cross-entropy
method, the planner PlaNet uses, but through the shared protocol only, so it
works on every family's world model: one trained with its agent, or alone
from a dataset (``dreamer-wm``, ``iris-wm``, ``diamond-wm``, ``mdrnn``).

.. code-block:: python

    from simulusion.agents import CEMPlanner, PlanningAgent, run_episode
    from simulusion.world_model import load_world_model

    model = load_world_model("runs/dreamer-wm_.../world_model")
    agent = PlanningAgent(model, CEMPlanner(horizon=12, candidates=500))
    episode_return = run_episode(env, agent)

A model without rewards can plan to a goal image instead, if it has a latent
to compare (``spec.embed_dim``). What a plan is scored by is an
:class:`Objective`; :class:`GoalPlanningAgent` uses :class:`GoalObjective` and
runs on :mod:`simulusion.benchmarks.goal_reaching`:

.. code-block:: python

    agent = GoalPlanningAgent(model, CEMPlanner(horizon=5, candidates=300))
    result = run_goal_reaching("pusht", agent, "data/pusht")
"""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from typing import Any, Deque, Mapping, Optional, Protocol, cast

import numpy as np
import torch

from simulusion.world_model.protocol import (
    LatentWorldModel,
    Rollout,
    State,
    WorldModel,
    WorldModelSpec,
)


class Objective(Protocol):
    """What a planner minimises."""

    def validate(self, spec: WorldModelSpec) -> None:
        """Raise ``ValueError`` if a model with this spec cannot be scored."""
        ...

    def cost(self, model: WorldModel, rollout: Rollout) -> torch.Tensor:
        """Cost of each imagined sequence, ``(N,)``; lower is better."""
        ...


@dataclass(frozen=True)
class RewardObjective:
    """Maximise the discounted predicted return, up to a predicted ending."""

    discount: float = 0.99

    def validate(self, spec: WorldModelSpec) -> None:
        if not spec.has_reward:
            raise ValueError(
                f"Planning needs predicted rewards; the {spec.family} world model has no reward head."
            )

    def cost(self, model: WorldModel, rollout: Rollout) -> torch.Tensor:
        rewards = rollout.rewards
        assert rewards is not None
        if rollout.terminated is not None:
            # Rewards after a predicted ending do not count.
            ended = rollout.terminated
            alive = torch.cumprod(
                torch.cat([torch.ones_like(ended[:, :1]), ~ended[:, :-1]], 1).float(),
                dim=1,
            )
            rewards = rewards * alive
        steps = torch.arange(
            rewards.shape[1], device=rewards.device, dtype=torch.float32
        )
        return -(rewards.float() * self.discount**steps).sum(dim=1)


class GoalObjective:
    """End as close as possible to a goal, in the model's latent space.

    The cost is the squared distance between the latent after the last step
    and the goal's, as in DINO-WM and LeWorldModel.

    Args:
        goal: The goal's latent, ``(D,)`` or ``(1, D)``.
    """

    def __init__(self, goal: torch.Tensor) -> None:
        self.goal = goal.reshape(1, -1)

    @classmethod
    def from_frame(cls, model: WorldModel, frame: Any) -> "GoalObjective":
        """The goal shown in one frame, encoded by ``model``."""
        _require_latent(model.spec)
        frames = np.stack([np.asarray(frame)] * max(model.spec.context_frames, 1))
        return cls(cast(LatentWorldModel, model).embed(model.encode(frames[None])))

    def validate(self, spec: WorldModelSpec) -> None:
        _require_latent(spec)
        if self.goal.shape[1] != spec.embed_dim:
            raise ValueError(
                f"The goal has {self.goal.shape[1]} dimensions, the model's latent "
                f"{spec.embed_dim}."
            )

    def cost(self, model: WorldModel, rollout: Rollout) -> torch.Tensor:
        latent = cast(LatentWorldModel, model).embed(rollout.state)
        return (latent - self.goal).float().pow(2).sum(dim=1)


def _require_latent(spec: WorldModelSpec) -> None:
    if spec.embed_dim is None:
        raise ValueError(
            f"Planning to a goal needs a latent to compare; the {spec.family} "
            "world model has none (spec.embed_dim is None)."
        )


class Planner(Protocol):
    """Searches for the action sequence with the lowest cost."""

    horizon: int

    def plan_sequence(
        self, model: WorldModel, state: State, objective: Optional[Objective] = None
    ) -> torch.Tensor:
        """The best plan from ``state``, ``(H, n)`` float or ``(H,)`` int64."""
        ...


@dataclass
class CEMPlanner:
    """Cross-entropy-method planning over a world model's imagined futures.

    Each of ``iterations`` rounds samples ``candidates`` action sequences of
    length ``horizon``, imagines them all in one batched rollout, and refits
    the sampling distribution to the ``elites`` with the lowest cost: by
    default the highest discounted predicted return, or any other
    :class:`Objective`. Continuous actions are Gaussian (clipped to the action
    bounds); discrete ones are a categorical per step. Sequences whose cost is
    not finite (a diverged rollout) are never elites.

    Attributes:
        horizon: Steps per imagined sequence.
        candidates: Sequences per round.
        iterations: Refitting rounds.
        elites: Best sequences each refit uses.
        discount: Per-step discount of imagined rewards, for the default
            objective.
        init_std: Initial standard deviation of continuous actions, in units
            of the model's ``ActionSpec.std`` when it has one.
        min_std: Floor on the refitted standard deviation, in the same units.
        smoothing: Weight of the old distribution in each refit (0 = none).
    """

    horizon: int = 12
    candidates: int = 500
    iterations: int = 5
    elites: int = 50
    discount: float = 0.99
    init_std: float = 1.0
    min_std: float = 0.05
    smoothing: float = 0.0

    def plan(
        self, model: WorldModel, state: State, objective: Optional[Objective] = None
    ) -> torch.Tensor:
        """The first action of the best plan from ``state`` (a batch of one).

        Returns ``(A,)`` float for continuous actions, a scalar int64 for
        discrete ones.
        """
        return self.plan_sequence(model, state, objective)[0]

    @torch.no_grad()
    def plan_sequence(
        self, model: WorldModel, state: State, objective: Optional[Objective] = None
    ) -> torch.Tensor:
        """The whole best plan: ``(H, A)`` float, or ``(H,)`` int64 if discrete."""
        spec = model.spec
        if objective is None:
            objective = RewardObjective(self.discount)
        objective.validate(spec)
        if self.elites > self.candidates:
            raise ValueError("elites cannot exceed candidates.")
        if min(self.horizon, self.iterations, self.elites) < 1:
            raise ValueError("horizon, iterations and elites must be at least 1.")
        device = model.device
        H, N = self.horizon, self.candidates
        batch = expand_state(state, N)
        action = spec.action
        # Continuous plans are Gaussian (mean, std); discrete ones categorical.
        mean = torch.zeros(H, action.n, device=device)
        if action.mean is not None:
            mean += torch.tensor(action.mean, device=device)
        elif action.low is not None and action.high is not None:
            mean += (action.low + action.high) / 2.0
        scale = torch.ones(action.n, device=device)
        if action.std is not None:
            scale = torch.tensor(action.std, dtype=torch.float32, device=device)
        std = (self.init_std * scale).repeat(H, 1)
        probs = torch.full((H, action.n), 1.0 / action.n, device=device)
        for _ in range(self.iterations):
            if action.kind == "continuous":
                samples = mean + std * torch.randn(N, H, action.n, device=device)
                if action.low is not None or action.high is not None:
                    samples = samples.clamp(action.low, action.high)
            else:
                samples = torch.multinomial(probs.repeat(N, 1), 1).view(N, H)
            imagined = model.rollout(batch, samples, decode=False)
            returns = -objective.cost(model, imagined)
            # topk ranks NaN above every number, so rank diverged plans last.
            finite = torch.isfinite(returns)
            top = returns.where(finite, -torch.inf).topk(self.elites).indices
            top = top[finite[top]]
            if len(top) == 0:
                raise RuntimeError(
                    "The cost of every imagined plan is NaN or infinite."
                )
            elite = samples[top]
            if action.kind == "continuous":
                new_mean = elite.mean(0)
                # The unbiased estimate of a single elite's spread is NaN.
                new_std = elite.std(0, correction=min(1, len(top) - 1))
                new_std = torch.maximum(new_std, self.min_std * scale)
                mean = self.smoothing * mean + (1 - self.smoothing) * new_mean
                std = self.smoothing * std + (1 - self.smoothing) * new_std
            else:
                counts = torch.nn.functional.one_hot(elite, action.n).float().mean(0)
                probs = self.smoothing * probs + (1 - self.smoothing) * counts
        if action.kind == "continuous":
            return mean
        return probs.argmax(dim=-1)


class PlanningAgent:
    """An agent that keeps recent frames and plans each action in the world model.

    Every :meth:`act` re-encodes the last ``context`` frames and the actions
    between them (the protocol's :meth:`~WorldModel.encode`), then plans
    from that state. Recurrent models (Dreamer, PlaNet, V + M) carry the
    whole history in their state, so a short context is only an
    approximation for them; models with a fixed window (IRIS, DIAMOND,
    Genie) see exactly what they were trained to see.

    Args:
        model: Any world model with a reward head.
        planner: How actions are chosen; :class:`CEMPlanner` by default.
        context: Frames kept; the model's ``max_context`` (or its
            ``context_frames`` when that is unbounded), at least 1.
    """

    def __init__(
        self,
        model: WorldModel,
        planner: Optional[CEMPlanner] = None,
        *,
        context: Optional[int] = None,
    ) -> None:
        spec = model.spec
        if spec.action.block > 1:
            raise ValueError(
                "PlanningAgent takes one environment action per model step; this "
                f"model's actions cover {spec.action.block}. Use GoalPlanningAgent."
            )
        self.model = model
        self.planner = planner if planner is not None else CEMPlanner()
        default = spec.max_context or max(spec.context_frames, 8)
        self.context = max(int(context or default), spec.context_frames, 1)
        self.frames: Deque[np.ndarray] = deque(maxlen=self.context)
        self.actions: Deque[Any] = deque(maxlen=self.context - 1)

    def reset(self, observation: Any) -> None:
        """Start an episode from its first observation."""
        self.frames.clear()
        self.actions.clear()
        frame = _frame(observation)
        # Pad with the first frame until there is enough context, taking
        # the "no-op" action 0 between the copies.
        for _ in range(self.model.spec.context_frames):
            self.frames.append(frame)
        for _ in range(len(self.frames) - 1):
            self.actions.append(_zero_action(self.model))

    def act(self) -> np.ndarray:
        """The action to take now."""
        if not self.frames:
            raise RuntimeError("Call reset(first_observation) before act().")
        frames = np.stack(self.frames)[None]
        actions = None
        if len(self.frames) > 1:
            actions = np.stack(list(self.actions)[-(len(self.frames) - 1) :])[None]
        state = self.model.encode(frames, actions)
        return self.planner.plan(self.model, state).cpu().numpy()

    def observe(self, action: Any, observation: Any) -> None:
        """Record the action just taken and the observation it led to."""
        self.actions.append(np.asarray(action))
        self.frames.append(_frame(observation))


class GoalPlanningAgent:
    """Plans to a goal image: an agent for :mod:`simulusion.benchmarks.goal_reaching`.

    It plans a sequence of model steps, executes the first ``execute`` of them
    and plans again from what it then sees. For models whose steps cover
    several environment steps (``ActionSpec.block``), it returns the block's
    actions one at a time and encodes context frames ``block`` steps apart,
    the spacing the model was trained on.

    The context holds the actions this agent returned, so the model's action
    bounds should be no wider than the environment's: an action the
    environment clips is not the one it executed.

    Args:
        model: A world model with a latent to compare (``spec.embed_dim``).
        planner: How plans are found; :class:`CEMPlanner` by default.
        execute: Model steps to execute before planning again. The whole plan
            by default, as in DINO-WM and LeWorldModel; 1 replans every step.
            The goal cost looks only at the end of a plan, so replanning long
            before it postpones the arrival: with 1 of ``H`` steps executed,
            each covers only about ``1/H`` of the distance left.
        context: Frames encoded; the model's ``max_context`` by default (8, or
            its ``context_frames`` if more, when that is unbounded).
    """

    def __init__(
        self,
        model: WorldModel,
        planner: Optional[Planner] = None,
        *,
        execute: Optional[int] = None,
        context: Optional[int] = None,
    ) -> None:
        spec = model.spec
        _require_latent(spec)
        self.model = model
        self.planner: Planner = planner if planner is not None else CEMPlanner()
        self.execute = self.planner.horizon if execute is None else int(execute)
        if not 1 <= self.execute <= self.planner.horizon:
            raise ValueError(
                f"execute must be between 1 and the horizon ({self.planner.horizon})."
            )
        default = spec.max_context or max(spec.context_frames, 8)
        self.context = max(int(context or default), spec.context_frames, 1)
        past = (self.context - 1) * spec.action.block
        # Every environment step is kept: which frames are ``block`` apart
        # depends on when the next plan is made.
        self.frames: Deque[np.ndarray] = deque(maxlen=past + 1)
        self.actions: Deque[np.ndarray] = deque(maxlen=past)
        self.queue: Deque[np.ndarray] = deque()
        self.objective: Optional[GoalObjective] = None

    def reset(self, goal: Mapping[str, np.ndarray]) -> None:
        """Start a trial with the goal shown in ``goal["image"]``."""
        self.frames.clear()
        self.actions.clear()
        self.queue.clear()
        self.objective = GoalObjective.from_frame(self.model, _frame(goal))

    def act(self, observation: Mapping[str, np.ndarray]) -> np.ndarray:
        """The next environment action, after seeing ``observation``."""
        if self.objective is None:
            raise RuntimeError("Call reset(goal) before act(observation).")
        self.frames.append(_frame(observation))
        if not self.queue:
            plan = self.planner.plan_sequence(
                self.model, self._encode(), self.objective
            )
            steps = plan[: self.execute].cpu().numpy()
            if self.model.spec.action.kind == "continuous":
                steps = steps.reshape(-1, self.model.spec.action.env_n)
            self.queue.extend(steps)
        action = np.asarray(self.queue.popleft())
        self.actions.append(action)
        return action

    def _encode(self) -> State:
        spec = self.model.spec
        block = spec.action.block
        count = min(self.context, (len(self.frames) - 1) // block + 1)
        frames = [self.frames[-1 - block * i] for i in reversed(range(count))]
        taken = list(self.actions)[len(self.actions) - (count - 1) * block :]
        actions = [
            np.concatenate(taken[i : i + block]) if block > 1 else taken[i]
            for i in range(0, len(taken), block)
        ]
        # Models that need more frames than there are yet see the first one
        # repeated, with the "no-op" action 0 between the copies.
        while len(frames) < spec.context_frames:
            frames.insert(0, frames[0])
            actions.insert(0, _zero_action(self.model))
        return self.model.encode(
            np.stack(frames)[None], np.stack(actions)[None] if actions else None
        )


def run_episode(env: Any, agent: PlanningAgent, *, max_steps: int = 1000) -> float:
    """Play one episode of a Gymnasium-style ``env`` with ``agent``; returns its return."""
    observation, _ = env.reset()
    agent.reset(observation)
    total = 0.0
    for _ in range(max_steps):
        action = agent.act()
        env_action = (
            int(action) if agent.model.spec.action.kind == "discrete" else action
        )
        observation, reward, terminated, truncated, _ = env.step(env_action)
        total += float(reward)
        if terminated or truncated:
            break
        agent.observe(action, observation)
    return total


def expand_state(state: State, n: int) -> State:
    """Repeat a batch-of-one state ``n`` times along the batch dimension."""
    out: State = {}
    for key, value in state.items():
        if value.shape[0] != 1:
            raise ValueError(
                f"Planning starts from one state; '{key}' has batch {value.shape[0]}."
            )
        out[key] = value.expand(n, *value.shape[1:]).contiguous()
    return out


def _frame(observation: Any) -> np.ndarray:
    if isinstance(observation, dict):
        for key in ("image", "pixels", "rgb"):
            if key in observation:
                observation = observation[key]
                break
    return np.asarray(observation)


def _zero_action(model: WorldModel) -> np.ndarray:
    spec = model.spec.action
    if spec.kind == "discrete":
        return np.asarray(0)
    return np.zeros(spec.n, dtype=np.float32)


__all__ = [
    "CEMPlanner",
    "GoalObjective",
    "GoalPlanningAgent",
    "Objective",
    "Planner",
    "PlanningAgent",
    "RewardObjective",
    "expand_state",
    "run_episode",
]
