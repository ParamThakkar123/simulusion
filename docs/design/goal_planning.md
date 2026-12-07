# Design: planning to a goal through the `WorldModel` protocol

Status: steps 1 and 2 of the order of work are implemented (spec fields,
objectives, `GoalPlanningAgent`). The data importer, the `lewm` model, the
reproduction, MPPI and gradients are not. Written against 1.2.0 plus the
unreleased goal-reaching benchmark.

## Goal

Evaluate any capable world model on `simulusion.benchmarks.goal_reaching` by
planning to a goal image, starting with a reward-free latent model
(LeWorldModel, [arXiv:2603.19312](https://arxiv.org/abs/2603.19312), "LeWM").

```python
model = load_world_model("runs/lewm_.../world_model")
planner = CEMPlanner(horizon=5, candidates=300, iterations=30, elites=30, min_std=0.0)
agent = GoalPlanningAgent(model, planner)
run_goal_reaching(
    "pusht", agent, "data/pusht", env_kwargs={"size": 224, "action_mode": "relative"}
)
```

Not in scope: training through the protocol, world action models, VLAs, and
building multi-camera or language models (the interface for them is reserved
below).

## What existed, and what was missing

| Piece | Before | Missing |
|---|---|---|
| `CEMPlanner` | Works on any family with a reward head | Goal costs; returns only the first action |
| `PlanningAgent` | `reset(observation)`, `act()`, `observe(...)` | The benchmark calls `reset(goal)`, `act(observation)` |
| `WorldModel` | `encode`, `step`, `decode`, `rollout`, `save` | A latent to compare with a goal; models without a decoder |
| `ActionSpec` | One action per model step, scalar bounds | Action blocks (frame skip); the data's action scale |
| Gradients | Off everywhere | An opt-in path for gradient planners |
| Goal benchmark | Protocols, trials, `RandomGoalAgent` | An agent that plans |

## Constraints

1. **Existing models and callers keep working.** New spec fields have defaults
   that mean today's behaviour. Nothing is added to the `WorldModel` protocol
   itself: it is `runtime_checkable`, so a new required method would make
   `isinstance` reject third-party models that pass today.
2. **Capabilities are declared in `spec`**, as `has_reward` already is, and
   generic code checks them instead of the family name.
3. **Default planner results do not change** for the same seed.

## Protocol changes

### 1. A latent to compare: `embed`

```python
class LatentWorldModel(WorldModel, Protocol):
    def embed(self, state: State) -> torch.Tensor:
        """The current latent of ``state``, ``(B, D)``, for distances."""
```

`WorldModelSpec.embed_dim: Optional[int] = None` declares it. `WorldModelBase`
gets `embed`, which calls an optional `_embed` and raises a clear error when
`embed_dim` is `None`. Since every `WorldModelBase` therefore has the method,
`LatentWorldModel` is for type checkers only: generic code checks `embed_dim`.

Each family must choose its latent deliberately. A goal is encoded from a
single frame, so `embed` must not depend on history: for an RSSM the
deterministic state does, which makes it a poor goal distance. LeWM returns its
latest frame embedding. Other families stay without `embed` until someone shows
that their choice works.

### 2. Optional decoding

`WorldModelSpec.has_decoder: bool = True`. When false, `decode` raises, and
`rollout(decode=True)` fails before imagining anything, with a message naming
`decode=False`. `decode` stays in the protocol. `_decode` stops being abstract
and raises by default, and the contract tests check `has_decoder` first.

### 3. Action blocks

LeWM uses a frame skip of 5: one model step consumes 5 environment actions.

`ActionSpec.block: int = 1`. `n` remains the size of what `step` accepts, so for
Push-T `n = 10` and `block = 5`, and `env_n = n // block = 2`. Because `n` is
already the flattened size, `as_tensor`, `rollout` and the planners need no
change. Only the agent, which talks to the environment, splits blocks.
Blocks are for continuous actions; `block > 1` with discrete actions raises.

Rejected: a separate `(B, H, block, A)` layout. It would touch every adapter
and planner to save one reshape.

### 4. Action scale

CEM starts from a standard deviation of 1, which only makes sense in the units
the model was trained in. Scalar `low`/`high` cannot describe per-dimension
scales either.

`ActionSpec.mean` and `ActionSpec.std`: optional tuples of length `n`, the
training data's statistics. **Protocol actions are always in environment
units.** The model normalises inside `_step`, and planners start from
`mean + init_std * std`. `min_std` is scaled by `std` too. With `None`, planners
do exactly what they do now.

### 5. Gradients (last, not needed for LeWM)

Two things block gradients today, and both must change together:

- `WorldModelBase.step` runs under `no_grad`;
- `_to_tensor`, used by `rollout` and `ActionSpec.as_tensor`, detaches its input.

Proposal: `WorldModelSpec.differentiable: bool = False`, and `grad: bool = False`
on `WorldModelBase.step` and `rollout`. With `grad=True` a tensor action is kept
in the graph, and a model that is not `differentiable` raises. A family sets the
flag only with a test that action gradients match finite differences; sampled
tokens (IRIS, Genie) will not qualify. Planners must use
`torch.autograd.grad(cost, actions)`, so no gradient accumulates on the weights,
and must handle bounds themselves, because `clamp` has zero gradient outside them.

### Reserved: cameras, proprioception, language

Not built now. When it is, `encode` should also accept a mapping keyed like the
episode format (`frames`, `frames.<camera>`, `obs.<name>`, `language`), so data
and models share one vocabulary, and the spec should list the inputs a model
needs. A goal then becomes the same kind of mapping. Nothing above depends on
the observation being one image except `obs_shape`, which would describe the
main camera.

## Planning

### Objectives

What a plan is scored by becomes an argument, separate from how it is searched:

```python
class Objective(Protocol):
    def validate(self, spec: WorldModelSpec) -> None: ...
    def cost(
        self, model: WorldModel, rollout: Rollout
    ) -> torch.Tensor: ...  # (N,), lower is better


RewardObjective(discount=0.99)  # minus the return CEMPlanner computes today
GoalObjective(goal_embedding)  # squared distance of embed(rollout.state) to the goal
```

`GoalObjective` is LeWM's terminal cost, `||z_H - z_g||^2`. It needs only the
final state, which `Rollout` already has. Costs along the path would need
per-step latents in `Rollout`; add them when a method requires it.

### Planners

```python
class Planner(Protocol):
    horizon: int

    def plan_sequence(
        self, model, state, objective=None
    ) -> torch.Tensor: ...  # (H, n) or (H,)
```

- `CEMPlanner.plan_sequence` is today's loop, returning the whole final mean.
  `plan` stays and returns its first action. `objective=None` means
  `RewardObjective(self.discount)`.
- `MPPIPlanner` follows: the same sampling, with a softmax-weighted update in
  place of elites.

`RSSMPolicy`, PlaNet's own CEM, is left alone.

### `GoalPlanningAgent`

Implements the benchmark's `GoalAgent`:

```python
GoalPlanningAgent(model, planner, *, execute=None, context=None)
```

- `reset(goal)` encodes the goal frame once and clears the history and plan.
- `act(observation)` records the frame, plans if no actions are queued, and
  returns the next environment action.
- `execute` is how many **model** steps of a plan to run before replanning. The
  default is the whole horizon, as in LeWM; 1 is ordinary MPC. With a terminal
  cost, replanning early keeps postponing the arrival, so small values need a
  short horizon (or a cost along the path, which is not built).

Two details are easy to get wrong:

- **Context stride.** With `block = 5`, context frames must be 5 environment
  steps apart, with the 5 actions between them as one block. Consecutive frames
  would be out of distribution.
- **Start of a trial.** There is one frame and no history. LeWM must accept
  `context_frames = 1` up to `max_context = 3`, so nothing is padded with
  invented no-op actions.

## The first model: `lewm`

From the paper (Sec. 3, App. D):

| Part | Setting |
|---|---|
| Encoder | ViT-Tiny, patch 14, 224x224; `[CLS]`, then a 1-layer MLP with BatchNorm |
| Predictor | Causal transformer, 6 layers, 16 heads, dropout 0.1, actions through zero-initialised AdaLN, then the same kind of projector |
| History | 3 frames (Push-T, Cube), 1 (Two-Room) |
| Loss | Next-embedding MSE + 0.1 x SIGReg (1024 projections), no stop-gradient or EMA |
| Data | Batch 128, sub-trajectories of 4 frames and 4 blocks of 5 actions, 10 epochs |
| Planning | CEM, 300 samples, 30 elites, horizon 5 blocks, whole plan executed; 30 iterations on Push-T, 10 elsewhere |

Spec: `has_reward=False`, `has_decoder=False`, `embed_dim=192`,
`stochastic=False`. State: the last embeddings and the action blocks between
them, a growing window like IRIS's. BatchNorm and dropout make `eval()` matter.

It trains as a `lewm` task on the shared `Trainer`. The loader must produce
frame-skipped windows with action blocks and compute `mean`/`std`.

## Acceptance

1. **Toy model, CPU, in the unit tests.** An exact point-mass model with
   `block > 1`: `GoalPlanningAgent` reaches goals, executes blocks in order, and
   encodes frames at the right stride.
2. **Two-Room.** Clearly above `RandomGoalAgent`. This checks the pipeline and
   is not the headline: LeWM scores 87% there, below PLDM (97%) and DINO-WM (100%).
3. **Push-T.** The paper reports 96.0 ± 2.8%. Several training seeds, 50 trials
   each, recorded in the reproduction table, whose rules decide the status.
   `reproduced` requires no known deviation, so any difference in `PushTEnv` or
   the data limits a matching score to `partial`.
   With 50 trials at 96% the sampling error alone is about 2.8 points, so one
   seed proves little.

## Risks

- **Push-T data.** The paper uses DINO-WM's 20,000 expert episodes. Our scripted
  `BlockPusher` data is a different distribution, so a result on it is not a
  reproduction. We need an importer for the original data.
- **Storage.** DINO-WM publishes the data (`pusht_noise.zip`, 2.8 GB) as one
  video per episode, 18,685 for training and 21 for validation. Decoded, it is
  hundreds of GB, so the importer should keep the videos. Measure how fast
  4-frame windows can be read from them before training.
- **Environment differences (checked).** Replaying the logged actions of the 21
  validation episodes in `PushTEnv` keeps the pusher exact and the block within
  0.7 pixels and 0.6 degrees of the log, and from every start tried the logged
  actions reach their own goal 25 steps later (208 of 208). Frames differ from
  DINO-WM's renderer in about 0.2% of pixels, at edges. Success uses the rule
  in DINO-WM's and stable-worldmodel's code. Both run one physics step (10 ms)
  when a state is set, which `PushTEnv` does not. A few logged offsets exceed
  100 pixels: pass `max_offset=200` to replay them.
- **Unstated details.** The optimiser settings and action normalisation must be
  checked against the authors' code.

## Order of work

Each step is one pull request and is useful alone.

1. Spec fields (`embed_dim`, `has_decoder`, `block`, `mean`, `std`), `embed`,
   contract tests.
2. Objectives, `plan_sequence`, `GoalPlanningAgent`, toy-model tests. A seeded
   test pins today's `CEMPlanner.plan` output first.
3. Push-T data importer, environment replay check (done), loading benchmark.
4. `lewm` model, task and adapter; Two-Room.
5. Push-T reproduction.
6. `MPPIPlanner`, then the gradient path and a gradient planner.

Step 3 comes before the model because it carries the most risk, and its answers
could change the target.

## Decisions

Implemented as proposed: `n` is the flattened block size, and protocol actions
are in environment units.

Still open: **if the original Push-T data proves impractical**, is a result on our own
data enough for the first release? It would be recorded with the dataset as a
deviation, so at best `partial`.
