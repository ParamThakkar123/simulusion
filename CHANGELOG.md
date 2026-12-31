# Changelog

All notable changes to this project will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/),
and this project adheres to [Semantic Versioning](https://semver.org/).

## [Unreleased]

### Added
- "Train this in the platform" links: the README's algorithm table, the
  Dreamer, IRIS, DIAMOND and Genie notebooks, and the Dreamer and IRIS examples
  open the Simulusion Platform's new-training form with that model picked.
  Each link carries `utm_source=library` and where it was clicked
  (`utm_medium=readme`, `notebook` or `example`).
- TorchRL interop, `simulusion.interop.torchrl` (the new `torchrl` extra):
  `episode_to_tensordict` and `episodes_to_replay_buffer` turn episodes into
  TorchRL transitions and a replay buffer that samples transitions or slices;
  `tensordict_to_episodes` turns what a TorchRL collector gathered into
  episodes; `to_torchrl_env` wraps an environment from `make_env`; and
  `DreamTorchRLEnv` is a batched TorchRL environment inside any world model.
- `LeRobotEpisodes("lerobot/pusht")` reads a LeRobot dataset straight from the
  Hugging Face Hub: the metadata first, then each episode's Parquet and video
  files as it is read (`download()` fetches them all at once). `simulusion
  datasets import lerobot <owner>/<name> <out>` takes a repo id too.
- `export_lerobot(episodes, out_dir)` and `simulusion datasets export lerobot`
  write episodes as a LeRobot v3.0 dataset.
- `make_env("pusht", backend="lerobot")` runs LeRobot's simulation
  environments (`gym-pusht`, `gym-aloha`, `gym-xarm`) as image environments,
  with the robot's position as `state` and the task's `is_success` in `info`.
- `from_pretrained` for every registered model, from a local path or a
  Hugging Face Hub repo id: `Planet`, `LeWM` and `ModularRSSM` gain
  `from_pretrained` and `save_pretrained`, and `simulusion.from_pretrained(name,
  path_or_repo)` loads any model by its registry name.
- `load_world_model("owner/name", family)` downloads a Hub repo itself
  (`revision=` picks a branch, tag or commit), so the demo models load without
  `snapshot_download`.
- The docs' home page, the gallery and the README say where to record
  environments, replay them and train these models: the Simulusion Platform.
  The README's platform link pointed at a private repository; it now goes to
  www.simulusion.co.
- `TorchVectorizedEnv(max_restarts=N)` replaces failed workers (#98).
- `scripts/benchmark_vector_env_speed.py` compares `TorchVectorizedEnv`'s
  throughput with a single environment's (#99).
- `MetricsLogger(enable_mlflow=True)` logs scalars and videos to MLflow, with
  the new `mlflow` extra (#68).
- `simulusion play --model iris` plays inside a trained IRIS agent: the real
  game, or a dream that continues from its last frames (#183).
- `python -m simulusion.inference.infer_diamond` plays real episodes with a
  trained DIAMOND agent and prints each return and the mean, without a display.
  `DiamondAgent.evaluate_episodes` returns them from Python (#184).
- The DIAMOND page documents resuming, the checkpoint format, evaluation and
  the paper's scores (#186).
- `MineDojoEnv` (`env_backend="minedojo"`) runs MineDojo's programmatic,
  creative and playthrough tasks with the image and one-hot action contract.
  Its curated action set maps onto MineDojo's `MultiDiscrete` space, and
  `craft_items`, `equip_slots` and `place_slots` add task verbs;
  `action_mode="multi_discrete"` passes the native vector through.
- `GodotRLEnv` (`env_backend="godot"`) runs Godot engine games built with the
  Godot RL Agents plugin, from an exported binary or the editor's Play button.
  It speaks the plugin's TCP protocol itself, so it needs no `godot-rl`
  install. Camera sensors become `image`, the other observations `state`.
  Checked against the BallChase and VirtualCamera example games.
- **Paper targets for every family that has a paper result**, in the
  reproduction table: PlaNet's six DMC tasks (Table 1), IRIS and DIAMOND on
  Atari100k Boxing, Pong and Breakout (their Tables 1), and DreamerV3 on
  walker-walk, cheetah-run and reacher-easy from joint states (Table 11).
  Each comes with its protocol: IRIS's and DIAMOND's are read from their
  config defaults, with tests pinning each value to the paper; PlaNet's is its
  Appendix A, written out because the library's defaults differ from it.
  `paper_protocol` takes an optional `task` (PlaNet's action repeat varies
  per task).
- `simulusion reproductions submit RUN_DIR --algorithm ... --benchmark ...
  --task ...` records a finished run: it reads the settings, seed, commit and
  final evaluation from the run's own files, prints the result with every
  deviation and the status it gives, and writes the JSON a pull request adds.
  `result_from_run_dir` now reads IRIS and DIAMOND runs as well as DreamerV3
  ones, and says why it cannot read PlaNet's or LeWM's.
- A "Reproduction result" issue template.

### Changed
- A family's status in the reproduction table is *not run* when it has paper
  targets and no runs yet, and *not reproduced* when it has runs and none
  matches; *experimental* now only means no paper result is recorded for it
  (Genie, DiT, I-JEPA, DreamerV1/V2). Before, all three read *experimental*.
- `result_from_run_dir` parses `run_config.yaml` as YAML instead of taking
  the first match of each key, so a top-level setting (IRIS's and DIAMOND's
  `eval_episodes`) is read too.

### Changed
- The docs links in the README, `demos/README.md`, `CITATION.cff` and the
  package metadata point at https://www.simulusion.co/docs. On GitHub Pages,
  each old docs page now redirects to the same page there instead of serving
  an out-of-date copy.

### Changed
- `CITATION.cff` names the release (`version`, `date-released`) and the PyPI
  package, and lists DreamerV3 and LeWorldModel. The release workflow updates
  the version and date with `simulusion/_version.py`, and a test keeps the two
  in step.

### Fixed
- Episode writers sharing a folder now claim distinct filenames. Appending
  also keeps existing episodes when the sequence reaches seven digits, and
  `EpisodeFolder` reads them back in number order.
- `create_model("genie-small")` built a 249M-parameter Genie, larger than
  `create_model("genie")` (147M), and `create_genie_small()` built a third,
  different model (147M). `GenieSmallConfig` is now narrower and shallower than
  `GenieConfig` in every component (57M), and `create_genie_small()` builds
  from it, so both paths agree. Checkpoints saved without a config and loaded
  through `create_genie_small()` defaults no longer match; pass their sizes
  explicitly.
- `make_minecraft_env(backend="minedojo")` sent MineDojo a bare action index,
  which its `MultiDiscrete` action space rejects. Actions are now translated
  into MineDojo's action vector, and `image_size`, which `minedojo.make`
  requires, defaults to 64x64.
- An exception in a `TorchVectorizedEnv` worker was swallowed and the parent
  waited forever, as it did when a worker process died. Both now raise
  `WorkerError`, with the worker's traceback (#98).
- The DIAMOND page's `train_diamond --game ... --preset ...` command, which the
  entrypoint rejects.

## [1.3.1] — 2026-12-23

### Changed
- Gymnasium is now a core dependency, so `DreamEnv`, `DreamVectorEnv` and
  `WorldModelEnv` work after a plain `pip install simulusion` (in 1.3.0 they
  needed `simulusion[gym]` and failed with `No module named 'gymnasium'`).
  It adds only pure-Python packages. Box2D and its pygame renderer stay in
  the `gym` extra.

## [1.3.0] — 2026-12-20

### Added
- **DreamerV3 behind the `WorldModel` protocol** (`DreamerV3WorldModel`,
  family `dreamer-v3`, alias `dreamerv3`). `as_world_model` accepts a
  `DreamerV3` or `DreamerV3Agent`, and `load_world_model(path, "dreamer-v3")`
  reads its training checkpoints. `encode` filters frames through the
  posterior, `step` samples the prior and reads the reward and continue heads
  at the state the action leads to, as DreamerV3 trains them; `terminated` is
  a continue probability below 0.5. Actions are indices for one-hot (Atari)
  models and `[-1, 1]` vectors otherwise. The model must encode exactly one
  image and no vectors. Previously `as_world_model` mistook a DreamerV3 for
  Dreamer V1/V2 and failed with an `AttributeError`.
- DreamerV3 runs record imagined rollouts: `replay_clips` now reads
  DreamerV3's replay buffer, whose row `t` holds the action and reward that led
  to frame `t`, and `DreamerV3ReplayBuffer.observation_array(key)` returns one
  input's stored observations.
- **LeWorldModel** (`create_model("lewm")`, aliases `leworldmodel` and `le-wm`;
  Maes et al., arXiv 2603.19312). A JEPA world model trained end to end from
  pixels with two losses: next-embedding prediction and SIGReg, which keeps the
  embeddings an isotropic Gaussian so they cannot collapse, with no EMA target,
  stop-gradient or decoder. Its parts are library components: `LeWMEncoder`
  (ViT with a CLS token, in `simulusion.vision`), `CausalAttention` (in
  `simulusion.blocks`), `BNProjector`, `ActionEmbedder`, `ARPredictor` (a
  causal transformer whose blocks are conditioned on the action through
  AdaLN-zero), `SIGReg` and `epps_pulley`. Defaults (`LeWMConfig`) follow the
  paper, including its SIGReg weight of 0.1 (Fig. 16 peaks near 0.09, the
  value the authors' code ships), and the authors' code where the paper is
  silent; SIGReg, the predictor, the action embedder and the projector match
  the reference module output for output.
- `LeWMWorldModel` (`lewm` family): LeWM behind the `WorldModel` protocol, with
  `encode_goal` and `goal_cost` for planning to a goal image. It has no
  decoder.
- **Goal-conditioned planning** for latent world models: `GoalCEMPlanner`
  (CEM over z-scored action sequences, minimizing the distance to the goal
  embedding), `GoalPlanningAgent` (receding horizon) and `run_goal_episode`.
- `simulusion train lewm` (`LeWMTask`): offline, reward-free training on
  episode folders or LeRobot datasets such as PushT, with the paper's AdamW,
  1% warmup, cosine decay and gradient clipping; the run exports a `lewm`
  world model.
- Latent-trajectory diagnostics from the paper: `temporal_straightness`, and
  `surprise` in `simulusion.models.lewm`.
- **Train agents inside any world model** (`simulusion.envs.DreamEnv`,
  `DreamVectorEnv`). A `WorldModel`, or a path to a saved one, becomes a
  Gymnasium environment (or a vector environment stepping many dreams in one
  batched model call). Dreams start from random clips of real episodes, observe
  the model's decoded frames, and take rewards and episode ends from its heads
  (or from a `reward_fn`, required for Genie). Each environment keeps its own
  PyTorch random state, so seeded dreams repeat without touching the global
  one, and `DreamEnv.snapshot()` / `restore()` replay a dream exactly.
- **Runs report to Simulusion Platform's dashboard**
  (`simulusion.training.report`). With `PLATFORM_URL` and `PLATFORM_TOKEN`
  set, the `Trainer` sends what is new in the run directory every few seconds
  from a thread of its own: metrics, status, config, provenance, the end of
  `train.log`, checkpoints and imagined rollouts. Training never waits on the
  network, and a failed report is retried. The platform's experiments set both
  variables. `trainer.report=false` turns it off. `simulusion sync RUN_DIR...`
  sends runs trained offline; sending again only adds what is new, and a
  resumed run reports to the same run (its key is in `<run>/.platform.json`).
  The platform's dashboard draws the metrics by section, compares runs, and
  plays imagined clips next to the real ones.
- **Imagined rollouts recorded during training.** At every evaluation the
  `Trainer` has the world model re-imagine `trainer.rollout_clips` real clips
  (default 2; 0 turns it off) for up to `trainer.rollout_horizon` steps, writes
  them to `<run>/rollouts/` and logs `rollout/psnr`, `rollout/psnr_copy` (the
  score of repeating the last context frame) and `rollout/reward_mae`. Clips
  come from held-out episodes or the newest replay. Recording leaves the random
  state and train/eval modes as they were, so it does not change training.
  Tasks can override `TrainingTask.rollout_clips`.
- Every `Trainer` run writes `status.json` (running, finished, interrupted or
  failed, with progress and any traceback) and `train.log`.
- **Reproduction table** (`simulusion reproductions`,
  `simulusion.benchmarks.reproductions`). Puts each paper's number next to
  Simulusion's recorded runs, with the source table, seeds, commit, hardware
  and every deviation from the paper's protocol. Statuses (reproduced,
  partial, below paper, not comparable, not run) are computed from the stored
  runs by fixed rules, never set by hand; the protocol a run must follow is
  read from the same presets the trainer uses. First entries: DreamerV3's
  local runs (DMC proprio and visual cartpole swing-up, Atari100k Boxing,
  Crafter, four BSuite settings). `result_from_run_dir` and `save_result`
  record a finished run.
- **Muon optimizer for DiT** (#138): `DiTConfig.OPTIMIZER` picks `"adamw"`
  (default, as in the paper) or `"muon"` (`model.OPTIMIZER=muon` on the
  `dit` task). Muon (`torch.optim.Muon`, PyTorch >= 2.9) trains the
  transformer's hidden weight matrices; the class-label embedding, the final
  layer, biases, norms and the patch embedding stay on AdamW. Muon uses
  `adjust_lr_fn="match_rms_adamw"`, so both share DiT's learning rate and
  weight decay. Checkpoints save and restore both optimizers' state. An
  unknown name, or `"muon"` on an older PyTorch, raises a clear error.
- **Goal-conditioned environments** (`simulusion.envs.goal`): the tasks on
  which reward-free world models (LeWM, DINO-WM, PLDM) are evaluated by
  planning to a goal image. `GoalEnv` is the shared contract: `reset` takes a
  start `state` and a `goal_state`, `get_state` / `set_state` expose the full
  physical state, `goal_observation()` renders the goal, and every step
  reports `success`, `goal_distance` and `state`. `make_goal_env(name)` and
  `make_env(..., backend=...)` create them.
  - `TwoRoomEnv`: point-mass navigation between two rooms through a door, as
    specified by PLDM (Sobal et al., 2025): no momentum, steps up to 2.45,
    moves that hit a wall stop there. Pure NumPy.
  - `PushTEnv`: Push-T (Chi et al., 2023) implemented on pymunk; a
    PD-controlled pusher and a T block, with DINO-WM's goal-reaching success
    (block pose and pusher). Extra `pusht`.
  - `OGBenchCubeEnv`: OGBench's cube manipulation (1 to 4 cubes) with pixel
    frames, arbitrary goal states and OGBench's 4 cm success. Extra `ogbench`;
    on Python 3.13, `python -m simulusion.install_dmc --ogbench`.
  - `ReacherGoalEnv`: DMC Reacher where the whole arm must match a goal pose
    (DINO-WM), with the target sphere hidden.

  Success thresholds the papers do not state (Two-Room radius, Push-T and
  Reacher tolerances) are arguments with documented defaults.
- **Offline data collection** for these environments:
  `simulusion.data.collect.collect_goal_episodes` and
  `simulusion datasets collect ENV OUT`, with scripted policies in
  `simulusion.envs.goal_policies` (PLDM's von Mises walk and a door-seeking
  heuristic for Two-Room, a block-seeking pusher for Push-T, OGBench's own
  cube oracle, and a PD pose-seeker for Reacher). Episodes record every
  frame's true state as `observations["state"]` and train like any episode
  folder.
- **Goal-reaching benchmark** (`simulusion.benchmarks.goal_reaching`): start
  in a logged state, reach the state `goal_offset` steps later within a step
  budget, scored by success rate. `GOAL_REACHING` holds LeWorldModel's
  settings (Two-Room 100 ahead in 150 steps; Push-T, Cube and Reacher 25
  ahead in 50). Any agent with `reset(goal)` and `act(observation)` can be
  evaluated; `RandomGoalAgent` gives the chance level.
- **`probe_world_model` and `simulusion probe`.** One call probes every latent
  of a world model for the true DMC state. It also scores the same model with
  one frame of context, untrained, and raw pixels, and probes imagined states.
  The `ProbeReport` saves as JSON and renders as Markdown. `simulusion probe`
  records (or reloads) the episodes at the model's input size and writes both
  files. A target that barely varies in the test frames gets no R² rather than
  a meaningless one (`scorable`).
- **Probing imagined states.** `rollout_probe` encodes real frames, imagines
  forward on the recorded actions, and reads each imagined state with a probe
  fitted on encoded latents. It reports R² per horizon next to the encoded
  latents' R² on the same frames, so the gap is what imagination costs.
- **Probes and disentanglement scores.** `fit_linear_probe` (ridge, one SVD for
  every penalty, chosen per target on a validation split) and `fit_mlp_probe`
  give held-out R² for each true-state variable. `dci` and `mig` score
  whether each variable lives in its own latent dimensions, grouping an
  angle's sin and cos, and a quaternion's parts, into one factor.
  `score_latents` runs them all on train / val / test splits. NumPy and
  PyTorch only.
- **Latents for every frame.** `WorldModelBase.encode_steps` returns the state
  after each frame, equal to `encode` on every prefix. Dreamer, PlaNet and
  World Models filter in one pass, and the other families batch one window per
  frame. `extract_latents` turns those states into named features (`deter`,
  `z`, codebook-embedded IRIS and Genie tokens, ...) aligned with a
  `ProbeDataset`'s targets. `pixel_features` and `reinitialized` give the
  pixel and untrained-network baselines.
- **Probe datasets** (`simulusion.evals.probing`). `collect_probe_episodes`
  records DeepMind Control episodes with MuJoCo's true state for every frame.
  `ProbeDataset` saves them as an episode folder and splits them by whole
  episodes. `ProbeDataset.targets()` turns the state into regression targets:
  hinge angles become sine and cosine, quaternions get a fixed sign, and the
  horizontal root position is left out under a camera that tracks the body
  (`unobservable_dims`). This is the first step toward probing which
  world-model latents recover the simulator's state. See `docs/source/probing.md`.
- **True physics state from DeepMind Control.** `DeepMindControlEnv` reports
  MuJoCo's `qpos`, `qvel` and `act` in `info["physics_state"]` on every step and
  through `env.physics_state()` after a reset, without changing the
  observation agents see. `env.physics_state_spec()` returns a
  `PhysicsStateSpec` naming each dimension and its kind (hinge angle, slide,
  free-joint position or quaternion, ...). This is the ground truth for probing
  which world-model latents recover the simulator's state.
- **Video game datasets** (#133). Retro console games through stable-retro
  (`pip install "simulusion[retro]"`): `record_retro` plays a game and records
  frames, button presses, rewards and episode ends; `import_retro_movies`
  replays `.bk2` movies of human play. Games without an emulator, such as
  Terraria, come in as gameplay video with optional per-frame input logs
  (`import_gameplay`), decoded a frame at a time and cut into clips.
  `FramePipeline` crops, resizes, converts to grayscale and skips frames
  (merging rewards, episode ends and actions), and `GamePreset`s bundle a
  game's source and pipeline: `street-fighter-2`, `super-mario-bros`,
  `super-mario-world`, `sonic`, `airstriker` and `terraria`. On the command
  line: `simulusion datasets record`, `datasets import video`,
  `datasets import retro-movie` and `datasets games`.

### Changed
- The PyPI development status is now `4 - Beta` instead of
  `5 - Production/Stable`: of the model families, only DreamerV3 has partly
  reproduced its paper so far (`simulusion reproductions`).

### Deprecated
- The `"torchscript"` export format (and its aliases `jit`, `ts`, `script`,
  `pt`), loading TorchScript with `load_exported`, and saving Torch-TensorRT
  `ir="ts"` modules. They warn with a `FutureWarning` and will be removed in
  Simulusion 2.0. PyTorch deprecated TorchScript in 2.5 and removed it from
  `torch.jit` in 2.16; use `format="exported_program"` (`.pt2`) instead.

### Fixed
- `format="torchscript"` on PyTorch 2.16, which removed `torch.jit.script`,
  `trace`, `save` and `load` from its public API. Exporting or loading
  TorchScript there now raises an error that points to
  `format="exported_program"` (`.pt2`) instead of an `AttributeError`, and
  `simulusion.export.torchscript_available()` says whether the installed
  PyTorch still has it. TorchScript keeps working on PyTorch < 2.16.
- `gmm_loss` with a batch dimension of size 1, for example inputs shaped
  `(5, 1, 4)`: it squeezed the batch axis along with the mixture axis, so
  `reduce=False` returned a `(5, 5)` result and `(2, 3, 1, 4)` raised a
  shape error (#232).

## [1.2.0] — 2026-11-23

### Added
- DreamerV3 demo results on Atari100k Boxing (83.3 at 400K frames with the 12M
  model; the paper reports 78 with 200M), a reduced Crafter run and BSuite
  (bandit, umbrella_length, memory_len), with gallery media and README clips.
  `demos/bsuite_scores.py` scores BSuite runs with BSuite's own analysis.
  BSuite mnist is not learned at 12M or 25M model size.
- **DreamerV3 Crafter preset.** `benchmark_config("crafter")` and the shared
  `crafter` benchmark: 1M steps, action repeat 1, one environment, replay ratio
  512 and the 200m model, from Table A.1 of the paper's first arXiv version (the
  published Table 2 has no Crafter row).
- **Crafter** (`CrafterEnv`, `env_backend="crafter"`): DreamerV3's Crafter
  benchmark with the `reward` and `noreward` tasks. `crafter_score` computes
  the benchmark score, the geometric mean of the 22 achievement success rates.
- **Memory Maze** (`MemoryMazeEnv`, `env_backend="memory_maze"`): the 9x9 to
  15x15 long-horizon memory tasks, with the target colour as an observation.
  `python -m simulusion.install_dmc --memory-maze` installs it on CPython 3.13.
- **Atari 100k protocols** (`Atari100kEnv`, `env_backend="atari100k"`): the 26
  games driven through ALE with the exact preprocessing of IRIS, DIAMOND, STORM
  or DreamerV3, taken from their reference code (sticky actions, no-op starts,
  life-loss episode ends, frame limit, resize filter and order), plus the IRIS
  and DIAMOND evaluation settings, which Dreamer's evaluation env uses.
- **Craftax** (`CraftaxEnv`, `env_backend="craftax"`): Craftax and
  Craftax-Classic, pixel and symbolic, through jitted single-env steps.
- Extras `crafter`, `craftax`, `memory-maze` and `atari100k`.
- **Minecraft Diamond** (`MinecraftDiamondEnv`, `env_backend="minecraft"`): the
  DreamerV3 benchmark environment on MineRL 0.4.4, following the reference code:
  25 flat actions with abstract crafting, +1 per milestone item once per episode,
  a health reward, 36000-step episodes, 100x block breaking, held jumps, a pitch
  limit, and image plus inventory, equipped-item and status vectors. A Malmo
  failure cuts the episode short (truncated) and the next reset restarts it.
- **BSuite benchmark protocol.** `BSuiteImageEnv` takes `obs_type="state"` (the
  flat observation vector DreamerV3 learns from), accepts bare names (`"catch"`
  is `"catch/0"`), records BSuite's CSV logs for scoring with `results_dir=`,
  and tracks the episode budget, at which Dreamer training now stops.
  `list_bsuite_settings` lists an environment's settings (468 in all).
- **DMLab-30 protocol.** `DMLabEnv` offers the fixed PopArt/R2D2 (15) and IMPALA
  action sets by name, embeds the instruction of `language_*` levels as
  `obs["instr"]` as in the DreamerV3 reference, and has `train`/`eval` modes for
  `*_train`/held-out levels. DMLab-30 levels can be named without their folder
  (`DMLAB30_LEVELS`, `resolve_dmlab_level`), and Dreamer configs default to the
  PopArt actions and train mode, and count Lab frames.
- **Benchmark protocol in Dreamer's `make_env`.** DMLab, Minecraft and BSuite
  end their own episodes, so `time_limit` does not apply to them, and they
  require `action_repeat=1` (DMLab repeats 4 frames inside Lab), as in the
  DreamerV3 reference. `minecraft_length` sets Minecraft's episode length.
- **DreamerV3 presets for BSuite, DMLab-30 and Minecraft Diamond.** A
  `minecraft` preset follows Table 2 (100M steps, replay ratio 32); the `bsuite`
  preset learns from the observation vector and `bsuite_settings` lists the 468
  settings; the `dmlab` preset uses the PopArt action set on training levels.
- **`docker/envs` image** with DeepMind Lab (built from source), the patched
  MineRL 0.4.4 and BSuite on Python 3.11, for the benchmarks that cannot be
  pip-installed on every platform.
- **Proprioceptive DeepMind Control observations.** `DeepMindControlEnv` takes
  `obs_type="state"` (Dreamer configs: `dmc_obs_type="state"`), which returns
  the task's state flattened into `obs["state"]` and skips rendering, for the
  Proprio Control benchmark. Pixel observations now carry `obs["state"]` too.

### Changed
- Every discrete adapter (BSuite, DMLab, Minecraft Diamond, Procgen and the new
  benchmarks) uses one shared one-hot action space instead of a private copy
  each. Procgen's now carries `one_hot = True` like the others, so agents treat
  its actions as categorical. Seeded action samples are unchanged.
- The `dmc` extras and `simulusion.install_dmc` require `labmaze-new>=0.0.3`,
  which builds labmaze's native extension with setuptools instead of Bazel, so
  `labmaze.RandomMaze` works on CPython 3.13, including Windows.

### Fixed
- DreamerV3 used a Gaussian policy on Crafter, Craftax and the native Atari
  100k protocol: their one-hot action Box (`one_hot = True`) was not
  recognised as discrete, and `make_env` replaced it with a plain Box through
  `NormalizeActions`. One-hot spaces now keep their marker and get the
  categorical policy, as BSuite, DMLab and Minecraft already did.
- DreamerV3 initializes its networks as the reference code does
  (`simulusion.layers.initializers`): every layer trunc-normal with fan-in
  scaling, the policy output scaled by `policy_outscale` (0.01), the reward
  and critic outputs zero. `reference_init=False` keeps PyTorch's defaults.
- DreamerV3 benchmark presets train while they act, as the reference does:
  one update per batch's worth of policy steps (`collect_steps` = 16 x 64 /
  replay ratio, in frames), instead of collecting 1000 frames and then running
  every update in one burst. Those presets also average training metrics
  over `log_every` frames (1000) before logging; `log_every` defaults to 0,
  logging every training step as before.
- A failed DreamerV3 CUDA graph capture no longer keeps the half-built graph's
  memory pool, which left the GPU full when training fell back to eager mode.
- `demos/dreamer_v3_demo.py` takes `--no-cuda-graphs`, for model sizes whose
  graph memory pools do not fit a small GPU.
- `demos/dreamer_v3_demo.py` sized its replay buffer for an action repeat of 2,
  so Atari100k runs (repeat 4) reserved twice the records they can store and
  ran out of memory on a 16 GB machine. The buffer now holds one record per
  agent step of the run.
- DreamerV3 benchmark presets collected 5000 frames with a random policy
  before training. The reference has no random prefill: the agent acts from
  the start and trains once replay holds one batch (16 x 64 agent steps).
  `benchmark_config` now sets `seed_steps` to that batch, in frames. This
  matters most for BSuite, whose score counts every episode: bandit spent half
  of its 10,000-episode budget acting at random.
- DreamerV3 updates were bound by kernel launches (about 90 small kernels per
  recurrent step): 2.4 s per update on an RTX 3050 laptop with the GPU mostly
  idle. The observe rollout (forward and backward) and imagination now replay
  as CUDA graphs (`cuda_graphs=True`, falling back to eager on CPU, under AMP,
  or if capture fails), taking an update to 0.36 s from joint states and 0.80 s
  from pixels. LaProp and adaptive gradient clipping use foreach kernels, and
  training metrics reach the host in one copy per update.
- DreamerV3's `actor_dist="auto"` chose a Gaussian policy for DMLab, BSuite and
  Minecraft, whose discrete actions are one-hot `Box` spaces; it now picks the
  categorical policy the paper uses.
- `create_config("dreamer-v3", model_size=...)` kept the 12M layer widths.
- Training DreamerV3 through `agent.train()` crashed at its first checkpoint,
  which expected DreamerV1/V2 update objects.
- `BSuiteImageEnv.max_episode_steps` returned the setting's episode count.
- **Plotting works with plotly 7**, which removed `plotly.graph_objs.Line`:
  importing it disabled all plotting, so `lineplot` and `plot_metrics` (and so
  `train_rssm`) crashed. plotly and scikit-learn are now imported separately,
  so line plots no longer need scikit-learn, and a missing package raises an
  `ImportError` naming the `viz` extra.
- **`@deprecated` on a class** recursed forever on construction; it now calls
  the original `__init__`. Deprecation warnings name the function (not
  "function"), point at the caller, and have no stray space before the reason.
- DeepMind Control episodes that end at the time limit (discount 1) are
  reported as truncations rather than terminations, so learners bootstrap the
  value of the last state. Every DMC task ends this way.
- The trained demo checkpoints for Dreamer, DreamerV2, PlaNet, IRIS, DiT and
  I-JEPA are on the Hugging Face Hub, in the
  [Simulusion demo models](https://huggingface.co/collections/simillusion/simulusion-demo-models-6ae0419992e0177bc1695362)
  collection. The README and the gallery link to them, and the gallery lists
  each repo with how to load it.
- **DreamerV3** (`create_model("dreamer-v3")`). Implements the paper's
  robustness techniques: categorical latents with 1% unimix and straight-through
  gradients, separate dynamics/representation KL terms with free bits, symexp
  two-hot reward and critic heads, percentile return normalization with a
  denominator limit, a critic EMA regularizer and replay loss, zero-initialized
  head outputs, and LaProp with adaptive gradient clipping. It trains through
  `DreamerAgent` on the shared Trainer, and its per-term losses, gradient norms
  and return scale are logged with the other training metrics.
- `DreamerV3Config` with the paper's Table 4 defaults and the 12M-400M model-size
  presets from Table 3; widths resolve from `model_size` and `update_steps`
  derives from `replay_ratio`.
- `CategoricalRSSM`, `DreamerV3Encoder`/`Decoder`/`Head`/`Actor`,
  `DreamerV3ReplayBuffer`, `BlockGRUCell`/`BlockLinear`, and a new
  `simulusion.optim` package exporting `LaProp` and `adaptive_grad_clip_`,
  all usable independently of the agent.
- Discrete action support in the shared Dreamer `make_env`: environments with a
  discrete action space are wrapped with `OneHotAction` instead of failing in
  `NormalizeActions`.
- `examples/dreamer_v3_example.py` and the {doc}`dreamer_v3` documentation page.
- DreamerV3 replay follows the paper's Methods section. Each record holds an
  observation with the action and reward that led to it, and the final
  observation of every episode gets its own record, so the reward and continue
  predictors at `s_t` learn `r_t` and `c_t` as in Eq. 1, and imagined rewards
  are read off at the state reached. Model states are stored in replay,
  replayed sequences start from them, and training writes fresh states back.
  Each minibatch is filled from the online queue first. Collection continues
  the open episode across calls instead of resetting the environment.
- DreamerV3 encodes several observations at once (`obs_keys`), as in the
  paper: image inputs are stacked into one CNN, vector inputs into one symlog
  MLP, and the decoder reconstructs each of them. By default it encodes the
  image, or the state vector when there is no image (DMC Proprio Control), plus
  a DMLab language instruction when present. Replay and checkpoints keep every
  input.
- DreamerV3's reward and continue predictors are 1-layer MLPs
  (`reward_layers`, `cont_layers`), the replay ratio counts policy steps
  (action repeat divided out, matching the paper's worked example), and replay
  capacity defaults to 5M (Table 4).
- DreamerV3 benchmark presets (`benchmark_config`, `BENCHMARKS`) follow Table 2
  of the paper: task lists, step budget, action repeat, replay ratio and model
  size for DMC Proprio and Visual Control, Atari, Atari100k, ProcGen, DMLab-30
  and BSuite, with each benchmark's environment settings (sticky actions and the
  full action set for Atari but not Atari100k, ProcGen hard mode with unlimited
  levels). Gym environments take `gym_make_kwargs`, which the Atari presets use
  to set ALE's `frameskip=1` so the action repeat of 4 is not applied twice.
- `demos/dreamer_v3_demo.py` trains DreamerV3 from a benchmark preset
  (resumable with `--resume`) and records the real-vs-imagined video, a policy
  video and the learning curve. The gallery and README show two runs on
  cartpole swing-up: from joint states with the paper's protocol (500k steps,
  final evaluation return 866), and from pixels (300k steps at replay ratio
  128, return 740-840 at the end).
- `simulusion play -m diamond`: press `S` in DREAM mode to save the last
  `--dream-buffer` dream frames (default 50) as `dream_<timestamp>.mp4`, with
  the actions and predicted rewards in `dream_<timestamp>.json`. Before, the
  only way to keep a dream was `--record` from the start.

### Changed
- `DreamerAgent` subclasses can pick their configuration class (`_config_cls`)
  and build their own algorithm core (`_build_core`) alongside `core_cls`.
  Passing a base `DreamerConfig` to a subclass agent carries over only the
  fields that were changed, so the subclass's tuned defaults are kept.

## [1.1.0] — 2026-10-25

### Security
- Raise the locked versions of dependencies with open Dependabot advisories:
  Pillow 13.0.0, certifi 2026.10.23, fsspec 2026.9.0, GitPython 3.2.1,
  nbconvert 7.17.2, filelock 4.2.4, virtualenv 21.14.13, setuptools 84.2.1,
  opentelemetry-api 1.45.1 and Werkzeug 3.1.9. `constraint-dependencies`
  now keeps each of them at or above its patched version.

### Changed
- `simulusion train MODEL` runs registered tasks on the shared Trainer.
  Commands written for the older per-family entrypoints (a `--config` without
  `task:`, or flat overrides such as `total_epochs=100`) still reach them, as
  does `--legacy`.
- **The per-family training entrypoints run on the shared Trainer.**
  `DreamerAgent.train()`, `IRISTrainer.train()`, `DiamondAgent.train()`,
  `Planet.train()` / `train_planet.main`, `GenieTrainer.train()`,
  `DiT.fit()` / `train_dit`, `JEPAAgent.train()`, `train_convae`,
  `train_mdn_rnn` and `train_controller` keep their signatures, return values
  and the files they always wrote, through one helper
  (`simulusion.training.legacy.fit_legacy`). Their own loops are gone. They
  now also write resumable checkpoints and `run.json` / `run_config.yaml` /
  `train_metrics.jsonl` into the same folder. Small differences (checkpoint
  step names, IRIS/DIAMOND not evaluating after epoch 0, MDN-RNN latents
  sampled per batch, the controller scored in one process) are listed in the
  trainer guide. W&B sweeps of `JEPAAgent.train` still use `train_jepa`.
- The Trainer keeps the best evaluation's checkpoint (`best_metric`,
  `best_mode`), lets a task end training early (`TrainingTask.should_stop`),
  and writes the last checkpoint after the final evaluation.
- Episode folders read World Models rollout files (per-step `observations` /
  `actions` / `rewards` / `terminals`) directly.

### Fixed
- `ReduceLROnPlateau.state_dict()` included the live optimizer, so any
  checkpoint holding it (`train_convae`'s and `train_mdn_rnn`'s `best.tar`)
  could not be loaded with `weights_only=True`, as the repo loads everything.
- The World Models controller's real-environment rollouts unpacked
  `GymImageEnv.reset()` as a Gymnasium `(obs, info)` pair; it returns the
  observation alone, so every rollout failed.
- A resumed DIAMOND run kept a replay buffer only as large as it was at the
  checkpoint: `save_checkpoint` recorded the trimmed length as the capacity.
  Its replay and observation side files are now found next to the
  checkpoint even after the directory moves.
- The World Models CMA-ES controller search minimised the episode return
  instead of maximising it, and its rollouts called `Controller` with two
  arguments where `forward` takes one, so every rollout raised.
- `GenieWorldModel.encode` without actions failed for Genie's default mean-
  pooled latent actions, which infer one action per clip.
- `train_world_model`'s rollouts saved each environment's raw observations,
  so for vector-observation environments (Pendulum, BipedalWalker) the VAE
  trained on three-number "frames". Rollouts are now recorded as the 64x64
  frames the controller later acts on, rendered where needed, with actions
  as the controller emits them. The controller's environment is made with
  `render_mode="rgb_array"`, so such environments are no longer seen as grey
  bands. `generate_rollouts` generates only the missing rollouts, no longer
  drops the remainder when splitting work across workers, and runs in-process
  with one worker. The action size of a discrete environment was read as 0.
- `train_world_model.test_trained_model` failed on its first step (it
  unpacked `GymImageEnv.reset()` as a pair and called `Controller` with two
  arguments) and assumed the default model sizes. It now plays the trained
  models through the controller's own rollout code, with sizes read from
  the checkpoints, and returns the episode returns.
  `train_world_model_carracing` was an older copy of the same script; it is
  now `train_world_model` with `--env CarRacing-v3` by default.
- `CarRacing-v2`, the default environment of `WMControllerConfig` and the
  name in the docs, does not exist in the supported Gymnasium versions;
  it is `CarRacing-v3`.
- The Atari 100k runner reported the mean of the two quartiles as the IQM,
  always reported a standard deviation of 0 (it read a key IRIS's evaluation
  does not return), trained every game into one folder so their runs wrote
  over each other, and dropped failed games silently. The IQM is now the
  interquartile mean, each game trains in its own folder, failures are listed
  under `errors` in the results file, and unknown games raise instead of
  scoring against a made-up baseline. `main` takes `games=[...]`,
  `save_dir` and `eval_episodes`.
- The PlaNet encoder `view`ed a convolution output that can be
  non-contiguous, so `train_rssm` failed on the replay buffer's batches.
  `train_rssm.main` takes its sizes and paths as flags instead of writing to
  the working directory, and no longer stops in `pdb`.

### Renamed
- **Synora is now Simulusion.** The distribution is `simulusion` on PyPI
  (`pip install simulusion`, extras as `simulusion[gym]`), the package is
  `import simulusion`, the CLI commands are `simulusion` / `simulusion-train`,
  and environment variables use the `SIMULUSION_` prefix. Nothing was published
  under the Synora name, so there is no `synora` import alias. Checkpoints load
  unchanged: they are state dicts read with `weights_only=True`.

### Added
- **One trainer for every family** (`simulusion.training.Trainer`). Any
  training task runs to a step budget on one device (CPU, a GPU or MPS) with
  one precision setting (`fp32` / `bf16` / `fp16` / `auto`), gradient
  accumulation, logging to `metrics.jsonl`, periodic evaluation, early
  stopping, atomic checkpoints with resume (bit-exact; replay buffers
  included for online agents) and export of the trained world model.
  Training runs in one process; there is no data-parallel or multi-GPU
  training.
  Tasks: `dreamer`, `dreamer-v1`, `dreamer-v2`, `planet`, `iris`, `diamond`
  (agents, collecting online), `dreamer-wm`, `iris-wm`, `diamond-wm`, `genie`,
  `vae`, `mdrnn` (world models from data), `controller` (World Models' C by
  CMA-ES, in the real environment or inside the dream), `dit` and `jepa`.
  Write your own with `TrainingTask` and `register_task`. See the new "One
  Trainer for Every Model" guide.
- **Declarative run configs.** One YAML names a task and fills `trainer:` and
  the task's sections; `key=value` overrides reach any nested field and
  unknown keys fail with their dotted path. Every run writes its resolved
  `config.yaml` (pass it back with `--config` to repeat the run) and
  `run.json` (git commit and dirty flag, package versions, GPUs, command
  line). Shipped configs for every task are in `simulusion/configs/runs/`.
  `simulusion train` runs them; `simulusion.run_training()` from Python.
- **World models train without their agent.** The `-wm` tasks fit Dreamer's,
  IRIS's or DIAMOND's world model to recorded episodes with no environment
  and no policy, and `simulusion.agents.PlanningAgent` / `CEMPlanner` act
  through any world model with a reward head by planning in it.
- **One episode format for video, RL and robot data** (`simulusion.data`): an
  `.npz` per episode with frames, optional actions / rewards / episode ends
  between them, extra cameras, proprioception and a language instruction;
  `EpisodeFolder` / `EpisodeWriter`, and `SequenceDataset` windows that never
  cross an episode boundary. A reader for local LeRobot datasets (v2.x and
  v3.0; `pip install simulusion[lerobot]`), a converter for RLDS episodes,
  `simulusion datasets import lerobot` and `simulusion datasets info`.
- `MixedPrecision` and `GradientUpdate` replace the hand-written GradScaler
  blocks in Dreamer, IRIS, DIAMOND, Genie, PlaNet, ConvVAE and MDN-RNN.
  `use_amp` still selects what it did, so results are unchanged.
- **One `WorldModel` protocol for every family** (`simulusion.world_model`):
  `encode` / `step` / `rollout` / `decode` / `save`, with the same frame,
  action and state conventions everywhere. `as_world_model(model)` wraps a
  trained Dreamer (V1/V2), PlaNet, IRIS, DIAMOND, Genie or (ConvVAE, MDN-RNN)
  model; `load_world_model(path, family)` reads each family's own training
  checkpoints, and any world model saves to one directory format.
  `WorldModelSpec` says what a model reads and predicts (action space, context
  length, reward and termination heads). Steps go through each family's own
  code: IRIS matches `imagine_rollout`, Dreamer its stepper, PlaNet its
  planner. A DIAMOND world model loads without the Atari emulator or replay
  buffer. JEPA and DiT have no adapter, since neither is action-conditioned.
  See the new "One interface for every world model" guide.
- A demo per model in `demos/` (Dreamer, DreamerV2, PlaNet, ModularRSSM,
  DIAMOND, IRIS, Genie, DiT, I-JEPA). Each trains from scratch on a 4 GB laptop
  GPU in one to two hours and records video of what it learned;
  `demos/run_all.py` reproduces all of them.
- A documentation gallery with the recorded clips, plus a "See it in action"
  section on every algorithm page and in the README.
- IRIS imagination replays each single-position Transformer step as a CUDA
  graph on GPU (`GraphedDecodeStep`). Outputs are identical; on an RTX 3050 a
  20-step imagination rollout drops from 11.4 s to 3.2 s, because the eager
  path spent most of its time launching ~55k small kernels. Disable with
  `agent.use_cuda_graphs = False`.
- `DreamerV1Agent` and `DreamerV2Agent`, the agents behind
  `create_model("dreamer-v1")` / `create_model("dreamer-v2")`.

### Fixed
- `create_model("dreamer-v1")` and `create_model("dreamer-v2")` raised a
  `TypeError`; they now build agents that train their own version.
- DreamerV2 could not train: its two-hot heads exposed `mean` as a method with
  an extra trailing axis, and its actor loss detached the lambda-returns, so the
  actor received no gradient. The actor also maximised `symlog` of the returns
  rather than the returns themselves (DreamerV2, Sec. 2.4); on DMC cartpole
  swing-up that pinned every action at -1 and stalled the return at ~75.
- DIAMOND's imagination paired each conditioning frame with the action taken one
  step later, so actor-critic training rolled the diffusion model forward on
  shifted actions.
- The TinyWorlds loader read each game's flat `(N, H, W, 3)` frame stream as
  grayscale clips, so every Genie sample was one scrambled frame; clip files
  also had channels interleaved across frames.
- Genie's video tokenizer reshaped the quantizer's channel-first output instead
  of permuting it, scrambling embeddings across positions. The decoder learned
  that layout, so every frame Genie generated from tokens decoded to noise.
  Genie models trained before this fix need retraining.
- Genie checkpoints saved after warmup failed to load with `weights_only=True`,
  and the trainer ignored `tokenizer_num_heads` / `action_num_heads`.
- DiT trained on CIFAR-10 in `[0, 1]` instead of `[-1, 1]`, a class-conditional
  run crashed at its final sampling step, its `config.yaml` omitted the class
  settings needed to reload it, and periodic checkpoints were one epoch late.

## [1.0.0] — 2026-10-04

First stable release, and the first under the name **Synora** (formerly
TorchWM). The public API surface documented in `docs/source/public_api.md` is
now covered by semantic versioning: breaking changes to it require a major
version bump and a deprecation cycle.

Because 0.5.0 below was never tagged or published, upgrading from TorchWM 0.4.2
— the last `torchwm` release on PyPI — also brings in every 0.5.0 change.

### Renamed
- **TorchWM is now Synora.** The distribution is `synora` on PyPI, the package
  is `import synora`, the CLI commands are `synora` / `synora-train`, and
  environment variables use the `SYNORA_` prefix. There is no `torchwm`
  import alias. Checkpoints load unchanged: they are saved as state dicts
  and read with `weights_only=True`, so they hold no module paths. Deployment
  bundle manifests record `synora_version` instead of `torchwm_version`.

### Known limitations
- Shared step-budget `train()` covers the Dreamer family; other models use
  their own trainers or `synora train`
- On CPython 3.13 the `dmc` extra installs everything except `dm_control`
  itself; run `python -m synora.install_dmc` to add it

### Added
- `synora.inference`, an efficient-inference and deployment toolkit (see the
  new *Efficient Inference and Deployment* guide):
  - `optimize_for_inference` / `InferenceModel`: eval + no-grad + one precision
    policy (`fp32`/`bf16`/`fp16`/`auto`) + optional `torch.compile` with CUDA
    graphs, channels-last and weight casting. Defaults are numerically
    identical to eager.
  - A stateful step interface (`make_stepper`, `DreamerStepper`,
    `IRISStepper`) and `DreamerStepModule`, a pure observe+act step with
    sampling noise as an input, ready for `torch.export`.
  - `benchmark_step` (p50/p90/p99 latency, throughput, peak memory) and
    `rollout_drift` (closed-loop divergence of an optimized step from a
    reference).
  - `quantize_weights`: weight-only int8 for `nn.Linear`, skipping VQ
    codebooks, RSSM stochastic heads and small layers by default; optional
    torchao backend.
  - `save_bundle` / `load_bundle`: deployment bundles with weights, config,
    exported artifacts, a manifest and per-artifact verification.
- `synora deploy inspect` and `synora deploy bench` CLI commands.
- Export formats `exported_program` (`torch.export`, `.pt2`) and `aoti`
  (AOTInductor), plus `load_exported` and `verify_export`.
- Temporal KV cache for the ST-transformer (`STKVCache`,
  `DynamicsModel.init_cache` / `forward_cached`). Genie generation takes
  `use_cache=True` to generate each frame in O(1) frames of compute instead of
  re-running the whole prefix. Off by default.
- `RSSM.observe_step` / `imagine_step` accept explicit `noise`, and
  `ActionDecoder.mean_action` gives a deterministic single-pass action.
- `python -m synora.install_dmc` (also `make install-dmc`) installs the
  DeepMind Control backend on CPython 3.13, where dm-control's `labmaze`
  dependency has no wheel and builds with Bazel. It uses the pure-Python
  `labmaze-new` and installs dm-control with `--no-deps`. `--check` verifies an
  environment, `--dry-run` prints the commands. It keeps the installed mujoco and
  matches dm-control to it, because mujoco 3.13 removed an enum mujoco-mjx still
  uses and upgrading would break the `brax` extra; `--upgrade-mujoco` opts out.
  `[tool.uv] constraint-dependencies` caps `mujoco<3.13` for the same reason
- CUDA, then Apple MPS, then CPU device selection
  (`synora.utils.device`)
- `worldmodels` extra (albumentations, cma); `hydra-core`/`omegaconf` in `ml`;
  `h5py` in `viz`; `ruff` in `dev`
- Throughput instrumentation: `synora.ThroughputMeter`, `synora.measure_steps`
  and `synora.tensor_nbytes` report steps/sec, ms/step and bytes shipped to the
  device per step, synchronising on CUDA so the timer measures execution rather
  than queueing
- Performance helpers: `synora.enable_performance_defaults` (cuDNN autotuning
  and TF32, no-ops without CUDA), `synora.maybe_compile` (opt-in
  `torch.compile` with an eager fallback) and `synora.to_channels_last`
- `GenieConfig.use_amp` / `GenieSmallConfig.use_amp` — autocast for Genie
  training, preferring bfloat16 where supported so no gradient scaler is needed
- Genie `VideoDataset` loads `.npy` / `.npz` / `.pt` clips, or video files when
  OpenCV (`synora[viz]`) is installed
- `DreamerConfig.perf_defaults` and `DreamerConfig.tf32`
- `RSSMPolicy(..., compile_rollout=True)` compiles the CEM candidate-rollout
  step, which runs `num_iterations * planning_horizon` tiny kernels per env step
- I-JEPA linear evaluation (`synora.training.eval_jepa`, exported as
  `synora.jepa_linear_probe` / `synora.load_jepa_encoder`), implementing the
  paper's Appendix A.2 protocol: frozen target-encoder, average-pooled patch
  tokens, LARS-trained linear head, and the published sweep over learning rate,
  weight decay, batch-norm head, and last-layer vs last-four-layer features
- `VisionTransformer.get_intermediate_layers()`, needed for the last-four-layer
  probe representation
- `synora/configs/experiments/jepa_small_gpu.yaml` — single-GPU preset
  that reduces only batch size, backbone, and epochs, leaving every method
  parameter at the paper's value
- `tests/models/test_jepa_paper_alignment.py`, pinning the I-JEPA masking,
  architecture, loss, and schedule details against the paper
- `synora eval --model jepa` runs the linear probe from the CLI, alongside the
  existing `--model diamond` FID/FVD/LPIPS path. The two evaluations share only
  `--checkpoint`, `--batch-size`, `--device` and `--output`; passing an option
  that belongs to the other model is an error rather than a silent no-op

### Changed
- TensorRT export compiles through Torch-TensorRT's `ir="dynamo"` frontend by
  default (was the legacy `ir="ts"`); pass `ir="ts"` to keep the old path.
- **Breaking: one package.** The implementation moved from `world_models/` into
  `synora/`, and the alias layer that made `synora.<name>` resolve to
  `world_models.<name>` is gone. `synora` is now the only import path —
  `import world_models` raises `ModuleNotFoundError`. Replace
  `from world_models.x import y` with `from synora.x import y`; the public
  `synora` surface is unchanged
- **I-JEPA defaults now reproduce the paper.** The shipped configuration
  previously combined the two worst settings in the paper's own ablations:
  `enc_mask_scale` was `(0.15, 0.2)` where the context block calls for
  `(0.85, 1.0)` (Table 9), and `num_pred_masks` was `1` where the paper uses `4`
  (Table 10: 9.0 vs 54.2 low-shot top-1). View augmentations were also enabled
  by default, contradicting the paper's central claim; `use_gaussian_blur`,
  `use_horizontal_flip` and `use_color_distortion` now default to `False`.
  `min_keep` is `10`, `crop_scale` is `(0.3, 1.0)`, and the optimizer follows
  Appendix A: batch 2048, warmup 1e-4 -> 1e-3 over 15 epochs, cosine to 1e-6
- I-JEPA learning rates are quoted at the paper's batch size of 2048 and scaled
  linearly to the effective batch size; set `lr_reference_batch_size = None` to
  opt out
- I-JEPA trains with the paper's L2 loss (`loss_type="l2"`) instead of the
  reference implementation's Smooth-L1, which remains available as
  `loss_type="smooth_l1"` alongside the literal per-block sum `"l2_sum"`
- `JEPAConfig.pred_depth` defaults to `None`, which selects the paper's
  predictor depth for the configured backbone (6 for ViT-B, 12 for ViT-L/H, 16
  for ViT-G) instead of silently building a 6-layer predictor for every model
- The multi-block mask sampler draws block scale and aspect ratio from
  independent uniforms, as Sec. 3 specifies, rather than sharing one draw
- No `GradScaler` is created for bfloat16 training, which does not need loss
  scaling; `torch.autocast` replaces the deprecated `torch.cuda.amp` entry points
- Dreamer keeps replay observations in `uint8` across the host-to-device copy.
  The buffer already stores `uint8` and `preprocess_obs` already casts on the
  device, so the old `torch.tensor(obs, dtype=torch.float32)` widened the batch
  on the host and moved four times the bytes for a cast that happened anyway —
  123MB per step at stock config, now 30.7MB. Transfers use `torch.from_numpy`
  (no extra host copy) and pinned, non-blocking staging on CUDA
- The ViT/I-JEPA backbone uses `scaled_dot_product_attention` instead of an
  explicit `softmax(q @ k^T * scale) @ v`, so the (B, heads, N, N) score matrix
  is never materialised. Every other attention block in the package already did.
  A custom `qk_scale` is passed through unchanged; outputs match the explicit
  form to 1.7e-16 in float64
- Target-network EMA updates (I-JEPA, DiT) use `torch._foreach_*`: one fused
  multi-tensor op per step rather than two kernels per parameter tensor, and
  `alpha=` applies the `(1 - m)` scale inside the add instead of allocating a
  scaled copy of every source tensor. Results differ by at most one ulp, in the
  fused form's favour — it rounds once where the explicit form rounded twice
- Dataloaders pin host memory when CUDA is present and keep workers alive across
  epochs. `tinyworlds` hardcoded `pin_memory=False`, and the ImageNet loaders
  respawned every worker at each epoch boundary
- FID/LPIPS/FVD share one frozen backbone per device instead of rebuilding (and
  re-downloading) Inception or VGG for every metric instance
- The PlaNet CEM planner runs under `torch.inference_mode` rather than
  `no_grad`, and no longer clones state before broadcasting it over candidates
- The Dreamer replay buffer's sequence sampler tests the episode-boundary
  rejection arithmetically instead of materialising the index window for every
  rejected draw. The RNG is consumed identically, so a given seed still yields
  exactly the same sequences
- uv no longer resolves the whole project through a CUDA-specific PyTorch index.
  `[tool.uv]` set `https://download.pytorch.org/whl/cu121` as the *default*
  index with `index-strategy = "unsafe-best-match"`, which routed every package
  through it and pinned contributors to one CUDA build regardless of hardware —
  contradicting the README. Resolution now comes from PyPI; add the index for
  your platform explicitly if you need a specific wheel set

### Removed
These were deprecated, or would have been frozen into the 1.x API, and go
before 1.0 instead of being carried through it:
- The `.export()` method TorchWM installed on every `torch.nn.Module` at import,
  and the `TORCHWM_NO_GLOBAL_EXPORT` switch for it. Synora no longer modifies
  `torch.nn.Module`: every `nn.Module` class in the top-level `synora`
  namespace gets `.export()` from `ExportableAgentMixin` (a test enforces
  this), and any other module goes through `synora.export_model`.
  `install_export_method` is gone with it.
- `torchwm.utils.jit_utils` (TorchScript helpers); use `synora.maybe_compile`
  for speed or `synora.export_model(..., format="exported_program")` for
  deployment.
- The `dreamer-v3` / `dreamerv3` registry names and the `DreamerV3` export.
  They built the same `DreamerAgent` as `dreamer` - there is no DreamerV3
  implementation - so the name promised an algorithm the library does not have.
- The `procgen` extra, which could never install on Python >= 3.11
- `dm-control` from the `dmc` extra on CPython 3.13 only, so
  `pip install synora[dmc]` no longer fails there. New `dmc-uv` extra keeps it
  unconditional for uv, which drops the `labmaze` pin through
  `[tool.uv] override-dependencies`
- `tools` is no longer installed as a top-level package
- `nginx.conf`, which proxied a frontend that no longer exists
- **Breaking:** the `synora.inference` operator
  package (`get_operator`, `OperatorABC`, `TensorSpec`, `DreamerOperator`,
  `JEPAOperator`, `IrisOperator`, `PlaNetOperator`). The operators only resized
  and normalized tensors, and `JEPAOperator` masked uniformly at random, which
  is not I-JEPA's masking at all. Preprocess inputs directly, or use
  `synora.transforms.image.make_transforms` and
  `synora.masks.MultiblockMaskCollator`
- **Breaking:** the unused `operator_state_dim` / `operator_action_dim` fields
  on `DiamondConfig`
- **Breaking:** the `minerl` and `minedojo` extras, and the `selenium` extra.
  Neither Minecraft extra could ever install — MineRL 1.x has no Python 3.11+
  release and MineDojo pins `gym==0.21.0`, whose sdist no longer builds — and
  between them they made `uv lock` unresolvable for the whole project.
  `synora.envs.minecraft_env` is unchanged; `docs/source/iris.md` documents the
  manual Python 3.10 install

### Fixed
- `pip install synora[gym]` crashed the README quick start on gymnasium 1.3:
  the `gym` extra required `pygame` directly while `gymnasium[box2d]` 1.3
  depends on `pygame-ce`, and the two install over each other, so rendering
  any classic-control environment died with an access violation. The extra
  no longer requires pygame itself; gymnasium brings the renderer it needs.
- FID and FVD could stall for minutes: `scipy.linalg.sqrtm` ran a recursive
  Schur decomposition on the product of two 2048x2048 covariances, which is
  rank-deficient whenever there are fewer samples than feature dimensions.
  The Fréchet distance now takes only the trace it needs, from the
  eigenvalues of a symmetric PSD matrix (`numpy.linalg.eigh`), which is exact
  and no longer needs SciPy.
- Constructing a `DreamerAgent` called `setup_logging("synora")`, which turned
  off propagation on the package logger, so every `synora.*` record stopped
  reaching the application's own logging handlers (and pytest's `caplog`).
  `setup_logging` now leaves propagation on and only adds its console handler
  when the root logger has none, so messages still print exactly once.
- MP4 videos (`StreamingVideoWriter`, `save_video`, `combine_videos`, Dreamer
  rollout videos and every `demos/record_*.py`) were encoded with OpenCV's
  `mp4v` fourcc (MPEG-4 Part 2), which no browser plays. They now go through
  the new `synora.utils.utils.Mp4Writer`, which writes H.264 via
  `imageio-ffmpeg` (added to the `viz` and `worldmodels` extras), falls back
  to OpenCV `avc1`, and only then to `mp4v` with a warning.
- `maybe_compile` only guarded the `torch.compile` wrap, but compilation is
  lazy, so a missing backend (e.g. no Triton on Windows CUDA builds) raised on
  the first call instead of falling back. The first call is now guarded too,
  and compiling an `nn.Module` keeps its `state_dict` keys.
- IRIS evaluation collected every raw frame and a per-step latent even with
  `render=False`, the default during training, and then discarded them. At the
  default `eval_episodes=100` and the 27000-step episode cap that is tens of GB
  held until the evaluation returns, so the OS could kill the process outright
  (in a notebook, the kernel just restarts). Both are now render-only
- IRIS evaluation reset the same environment `collect_experience` keeps a
  partial episode on, so the next collection step paired the stale pre-eval
  observation with the post-eval environment and wrote a transition that never
  happened into the replay buffer. Evaluation now runs on its own environment;
  when the caller supplied the environment, the in-flight collection episode is
  dropped instead
- Genie training on TinyWorlds could kill the process with no traceback (a
  notebook kernel just restarts) whenever `num_workers > 0`, the default:
  `TinyWorldsDataset` kept one HDF5 handle open from `__init__`, and forked
  DataLoader workers all read through that inherited handle, which HDF5 does
  not support. Each process now opens its own handle on first read. The same
  handle made spawned workers (Windows, macOS) fail with
  `TypeError: h5py objects cannot be pickled`
- System-metrics logging crashed training on GPU machines: `collect_system_stats`
  guarded `torch.cuda.utilization` with `hasattr`, which is always true, while
  calling it raises `ModuleNotFoundError` without NVML (`nvidia-ml-py`). The
  counter is now skipped with a single warning, and `nvidia-ml-py` is part of the
  `ml` extra
- Dreamer acted on the RSSM prior instead of the posterior, so the current
  observation was encoded and then ignored during collection and evaluation
  (also in `play dreamer` and `scripts/benchmark_infer.py`)
- Dreamer checkpoints omitted the critic (`value_model`); older checkpoints
  still load, keeping a fresh critic and skipping its optimizer state
- `Dreamer.evaluate(render=True)` raised `KeyError: 0`
- `use_disc_model=True` raised `TypeError` in the actor loss; the discount head
  output is now also scaled by `discount`, as in the reference implementation
- Time-limit truncations were stored as terminal transitions; the replay buffer
  now keeps episode boundaries and true terminations separately
- `DreamerConfig.env_instance` made startup crash while writing `config.yaml`
- `Dreamer(restore=...)` ignored its argument
- `DreamerAgent.train()` now always writes a final checkpoint
- PlaNet sampled latents with uniform instead of Gaussian noise; `rollout_prior`
  returned tuples; `get_init_state` conditioned the posterior on the stale
  deterministic state
- Genie's default 5120-wide dynamics model used 36 heads, which do not divide
  the width (now 40); attention layers validate `dim % num_heads`
- `create_model("genie"/"genie-small")` silently dropped tokenizer and
  latent-action widths/depths from the config; `tokenizer_num_heads` and
  `action_num_heads` are now honoured (default 16, which is what was always
  built)
- DIAMOND collection kept every frame of the current episode in memory
- `synora train --inproc` re-ran training without arguments on `TypeError`
  and in a subprocess on any other error
- `synora eval` / `synora play` imported modules that are not in the wheel;
  they now live in `synora.inference`, and the metrics package moved from the
  top-level `evals` to `synora.evals`
- `register_env_backend` backends were never used by `make_env`; a `dmc`
  backend was added
- Every `torch.load` in scripts and demos now uses `weights_only=True`
- IRIS play in `scripts/benchmark_infer.py` reset the policy LSTM every step
- MP4 video logging wrapped uint8 frames around; GIFs are written with Pillow
  instead of the undeclared moviepy
- `MUJOCO_GL=egl` is only defaulted on Linux (macOS has no EGL)
- A broken W&B install no longer breaks importing JEPA training
- The multi-block mask sampler raised no error when `min_keep` exceeded the
  patches a block can hold; it now fails with an explanatory message instead of
  looping forever
- The test suite can run to completion in a single process again. Every
  `nn.Module` holds reference cycles, so a model built in a test is reclaimable
  only by CPython's cyclic collector — which triggers on allocation *counts*,
  not bytes, so a handful of very large tensors never trips it. The suite
  retained ~4.4GB (1.6GB from `tests/models/test_genie.py`, 1.4GB from
  `tests/evals/test_evals.py`) and died partway through with either
  `RuntimeError: can't start new thread` or a Windows access violation. A new
  `tests/conftest.py` collects after each test; the suite now finishes, at about
  15% more wall-clock

## [0.5.0] — 2026-07-27 (never tagged or published)

### Added
- Real PEP 561 typing stub: `torchwm/__init__.pyi` now declares every public
  export instead of falling back to `Any`, generated from the export map by
  `python -m tools.gen_type_stub` and verified in CI. `torchwm` ships a
  `py.typed` marker so the re-exports stay typed
- `torchwm play -m dreamer` — interactive REAL/DREAM playback for Dreamer
  checkpoints alongside DIAMOND (`scripts/play_dreamer.py`)
- `CODE_OF_CONDUCT.md` (Contributor Covenant 2.1)
- CI job running the full test suite with every optional backend installed —
  the configuration a contributor gets from `CONTRIBUTING.md`, previously
  untested
- Tests asserting every `__all__` entry resolves, that the stub matches the
  export map, and that the README algorithms table matches the model registry
- Complete `torchwm` public import surface: every implementation submodule is now
  reachable through the friendly namespace (`from torchwm.models import Dreamer`,
  `import torchwm.envs`, ...), not just top-level factory helpers
- `dmc` optional-dependency extra (`pip install torchwm[dmc]`) that installs
  `dm-control` for the default DeepMind Control backend
- Actionable error from the DMC backend that names the missing `dm_control`
  dependency and points to `torchwm[dmc]` or the gym backend

### Changed
- README "Supported Algorithms" table now lists all 13 registered models
  (previously 5), keyed by the name `create_model()` accepts
- `viz` extra installs only what it uses (opencv, umap-learn, scikit-learn,
  plotly); the unused FastAPI/uvicorn/starlette/python-multipart entries and the
  duplicated docs dependencies are gone
- CI runs the test matrix on `push` to `main` only, not on every push to a PR
  branch, which ran the whole matrix twice per commit
- Documentation, examples, and scripts now import through the `torchwm` public
  namespace
- Quick-start examples (README, docs landing page, getting-started guide) now use
  the base-installable `Pendulum-v1` gym backend so they run on
  `pip install torchwm[gym]` out of the box; DMC usage is documented separately

### Fixed
- `torchwm.DreamerRSSM` and `torchwm.MujocoEnv` raised `AttributeError` on
  access: the export map pointed `DreamerRSSM` at a module that names the class
  `RSSM`, and `MujocoEnv` had no implementation behind it (it now resolves to
  `MuJoCoImageEnv`)
- README advertised a FastAPI visualization feature that does not exist
- `create_model("dreamer", env="walker-walk")` no longer raises a bare
  `ModuleNotFoundError`; the DMC dependency is installable and the error is clear
- Broken landing-page example that called `train(env_name=..., total_steps=...)`
  (the `train` method only accepts `total_steps`)
- Env-adapter tests patched non-existent module attributes
  (`torchwm.models.dreamer.env_wrapper.*`) and the wrong Gymnasium registry
  reference, causing 10 spurious failures
- Removed stray build artifacts (`nul`, empty `testsdata/` directories) and added
  `.gitignore` guards

## [0.4.2] — 2026-06-20

### Added
- Dreamer integration test for Pendulum-v1 wired into CI
- DIAMOND world model documentation
- `from_pretrained` and `from_config` class methods for Dreamer, IRIS, JEPA, Genie agents
- Gymnasium wrapper for world model environment
- ONNX export support for agents
- `py.typed` marker for PEP 561 type declarations
- PSNR evaluation metric

### Changed
- Restructured dreamer docs with separate V1/V2 theory and examples
- Stripped base deps to minimum, moved extras to optional groups
- Centralized version in `_version.py` as single source of truth
- Improved block exports and testing utilities

### Fixed
- Arbitrary code execution risk in pickle.load (hardened checkpoint/replay deserialization)
- Zero-element tensor reshape crash in ConvEncoder
- Empty sequence edge case in Dreamer training
- 25 GitHub Dependabot vulnerabilities (upgraded 8 packages)
- Dockerfile referencing removed `torchwm_ui` folder
- Replaced debug print calls with proper logging
- MyPy type errors across 40+ files
- Missing imports in `train_jepa.py` (mp, F, DistributedDataParallel)
- CI workflow and docs dependency config
- DreamerConfig documentation field sync

## [0.4.1] — 2026-06-01

### Added
- Modular RSSM with swappable LSTM/Transformer/MLP backbones
- Genie model support (video tokenizer, latent action model, dynamics model)
- Brax environment backend
- BSuite environment backend
- DMLab environment backend
- Procgen environment backend
- Robotics environment backend (gymnasium-robotics)
- Unity ML-Agents environment backend
- Sphinx documentation with auto-deploy to GitHub Pages
- Benchmark runners and reporting utilities
- CLI tools (`torchwm`, `torchwm-train`)

### Changed
- Migrated configs to dataclass style for consistency
- Improved lazy import architecture for faster CLI startup

### Fixed
- Cross-platform memory detection (Windows ctypes + Linux /proc/meminfo + psutil fallback)
- Environment wrapper stack consistency across backends

## [0.4.0] — 2026-05-15

### Added
- Initial public release
- Dreamer (V1/V2) agent implementation
- PlaNet agent implementation
- JEPA self-supervised learning agent
- IRIS sample-efficient RL agent
- DiT (Diffusion Transformer) support
- DIAMOND diffusion world model for Atari
- Core environment backends (DMC, Gym, Atari, MuJoCo)
- Replay buffers (Dreamer, IRIS, PlaNet)
- VQ-VAE and ConvVAE vision components
- HuggingFace Hub checkpoint loading
- TensorBoard and WandB logging integration
