"""Planning to a goal: objectives, action blocks and GoalPlanningAgent."""

from __future__ import annotations

import numpy as np
import pytest
import torch

from simulusion.agents import (
    CEMPlanner,
    GoalObjective,
    GoalPlanningAgent,
    PlanningAgent,
    RewardObjective,
)
from simulusion.benchmarks.goal_reaching import GoalTrial, evaluate_goal_reaching
from simulusion.world_model.protocol import (
    ActionSpec,
    Rollout,
    Transition,
    WorldModelBase,
    WorldModelSpec,
)

SIZE = 4


def _image(position) -> np.ndarray:
    """A frame whose first two channels are the position in [0, 1]."""
    frame = np.zeros((3, SIZE, SIZE), np.float32)
    frame[0], frame[1] = position
    return frame


class _PointModel(WorldModelBase):
    """The exact dynamics of :class:`_PointEnv`: latents only, no reward."""

    family = "point"

    def __init__(self, block: int = 1, max_context: int = 3, **action) -> None:
        self.device = torch.device("cpu")
        self.spec = WorldModelSpec(
            family="point",
            obs_shape=(3, SIZE, SIZE),
            action=ActionSpec(
                "continuous", 2 * block, -0.1, 0.1, block=block, **action
            ),
            max_context=max_context,
            has_reward=False,
            stochastic=False,
            has_decoder=False,
            embed_dim=2,
        )
        self.encoded: list = []

    def _encode(self, frames, actions):
        self.encoded.append((frames[0, :, :2, 0, 0], actions))
        return {"z": frames[:, -1, :2, 0, 0]}

    def _step(self, state, action):
        moves = action.reshape(len(action), self.spec.action.block, 2)
        return Transition(state={"z": state["z"] + moves.sum(1)})

    def _embed(self, state):
        return state["z"]

    def _save_weights(self, directory):
        return {}

    @classmethod
    def _load_weights(cls, path, manifest, device, options):
        return cls()


class _PointEnv:
    """A point that moves by its action; the part of GoalEnv the benchmark uses."""

    def reset(self, options):
        self.position = np.array(options["state"], np.float64)
        self.goal = np.array(options["goal_state"], np.float64)
        return {"image": _image(self.position)}

    def goal_observation(self):
        return {"image": _image(self.goal)}

    def get_state(self):
        return self.position

    def goal_distance(self, state, goal):
        return float(np.linalg.norm(state - goal))

    def step(self, action):
        assert action.shape == (2,)
        self.position = self.position + np.clip(action, -0.1, 0.1)
        distance = self.goal_distance(self.position, self.goal)
        info = {"goal_distance": distance, "success": distance < 0.03}
        return {"image": _image(self.position)}, 0.0, False, info


# The cost looks only at the end of a plan, so an agent that executes 1 of H
# steps before replanning covers about 1/H of the distance left each time: the
# replanning cases need a shorter horizon or a larger budget.
@pytest.mark.parametrize(
    "block,horizon,execute,budget",
    [(1, 10, None, 20), (1, 3, 1, 40), (5, 2, None, 20), (5, 2, 1, 60)],
)
def test_agent_reaches_goals_on_the_benchmark(block, horizon, execute, budget) -> None:
    torch.manual_seed(0)
    agent = GoalPlanningAgent(
        _PointModel(block),
        CEMPlanner(
            horizon=horizon,
            candidates=300,
            iterations=15,
            elites=30,
            init_std=0.1,
            min_std=0.001,
        ),
        execute=execute,
    )
    trials = [
        GoalTrial(np.array(start), np.array(goal), 0, 0)
        for start, goal in (((0.2, 0.2), (0.7, 0.6)), ((0.8, 0.3), (0.4, 0.8)))
    ]
    result = evaluate_goal_reaching(_PointEnv(), agent, trials, budget=budget)
    assert result.success_rate == 1.0


class _FixedPlanner:
    """Plans the same numbered actions every time."""

    def __init__(self, horizon: int, n: int) -> None:
        self.horizon = horizon
        self.plan = torch.arange(horizon * n).reshape(horizon, n) / 1000.0

    def plan_sequence(self, model, state, objective=None):
        return self.plan


def test_blocks_are_executed_in_order_and_context_is_block_steps_apart() -> None:
    model = _PointModel(block=3, max_context=3)
    agent = GoalPlanningAgent(model, _FixedPlanner(2, 6), execute=1)
    agent.reset({"image": _image((0.5, 0.5))})
    model.encoded.clear()
    taken = [agent.act({"image": _image((t / 100, 0.0))}) for t in range(10)]

    first_block = torch.arange(6).reshape(3, 2) / 1000.0
    np.testing.assert_allclose(np.stack(taken[:3]), first_block)
    # Planned at t = 0, 3, 6 and 9, each time from frames 3 steps apart.
    seen = [(frames[:, 0] * 100).round().int().tolist() for frames, _ in model.encoded]
    assert seen == [[0], [0, 3], [0, 3, 6], [3, 6, 9]]
    assert model.encoded[0][1] is None
    actions = model.encoded[-1][1]
    assert actions.shape == (1, 2, 6)
    np.testing.assert_allclose(actions[0, 0], np.concatenate(taken[3:6]))
    np.testing.assert_allclose(actions[0, 1], np.concatenate(taken[6:9]))


def test_a_new_trial_forgets_the_last_one() -> None:
    model = _PointModel()
    agent = GoalPlanningAgent(model, _FixedPlanner(4, 2))
    for _ in range(2):
        agent.reset({"image": _image((0.5, 0.5))})
        model.encoded.clear()
        first = agent.act({"image": _image((0.1, 0.1))})
        np.testing.assert_allclose(first, [0.0, 0.001])
        assert len(model.encoded[0][0]) == 1


def test_planner_searches_at_the_scale_of_the_data() -> None:
    """Dimensions in very different units, around a mean far from zero."""
    torch.manual_seed(0)
    model = _PointModel(mean=(50.0, 0.0), std=(10.0, 0.01))
    object.__setattr__(model.spec.action, "low", None)
    object.__setattr__(model.spec.action, "high", None)
    state = model.encode(_image((0.0, 0.0)))
    planner = CEMPlanner(horizon=1, candidates=300, iterations=10, elites=30)
    plan = planner.plan_sequence(model, state, GoalObjective(torch.tensor([60.0, 0.0])))
    assert plan.shape == (1, 2)
    assert abs(float(plan[0, 0]) - 60.0) < 1.0 and abs(float(plan[0, 1])) < 0.05


def test_reward_objective_stops_at_a_predicted_ending() -> None:
    rollout = Rollout(
        state={},
        frames=None,
        rewards=torch.tensor([[1.0, 1.0, 1.0], [1.0, 1.0, 1.0]]),
        terminated=torch.tensor([[False, True, False], [False, False, False]]),
    )
    cost = RewardObjective(discount=0.5).cost(_PointModel(), rollout)
    assert cost.tolist() == [-1.5, -1.75]


def test_capabilities_are_checked() -> None:
    model = _PointModel()
    state = model.encode(_image((0.0, 0.0)))
    with pytest.raises(ValueError, match="no reward head"):
        CEMPlanner().plan(model, state)
    with pytest.raises(ValueError, match="3 dimensions"):
        CEMPlanner().plan(model, state, GoalObjective(torch.zeros(3)))
    with pytest.raises(ValueError, match="no decoder"):
        model.decode(state)
    with pytest.raises(ValueError, match="no decoder"):
        model.rollout(state, torch.zeros(1, 2, 2))
    with pytest.raises(ValueError, match="execute must be"):
        GoalPlanningAgent(model, CEMPlanner(horizon=3), execute=4)
    with pytest.raises(ValueError, match="Use GoalPlanningAgent"):
        PlanningAgent(_PointModel(block=2))
    with pytest.raises(RuntimeError, match="reset"):
        GoalPlanningAgent(model).act({"image": _image((0.0, 0.0))})


def test_models_without_a_latent_cannot_plan_to_a_goal() -> None:
    from tests.agents.test_planning import _TargetModel

    model = _TargetModel("continuous")
    with pytest.raises(ValueError, match="needs a latent"):
        GoalPlanningAgent(model)
    with pytest.raises(ValueError, match="no latent"):
        model.embed(model.encode(np.zeros((3, 8, 8), np.float32)))


def test_action_spec_validates_blocks_and_scales() -> None:
    assert ActionSpec("continuous", 10, block=5).env_n == 2
    for bad in (
        dict(kind="continuous", n=10, block=3),
        dict(kind="continuous", n=2, block=0),
        dict(kind="discrete", n=4, block=2),
        dict(kind="continuous", n=2, std=(1.0,)),
    ):
        with pytest.raises(ValueError):
            ActionSpec(**bad)
