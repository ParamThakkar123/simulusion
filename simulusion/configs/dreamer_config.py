from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from simulusion.configs.serialization import SerializableConfigMixin


@dataclass
class DreamerConfig(SerializableConfigMixin):
    """Configuration container for Dreamer training, evaluation, and environment setup.

    This class centralizes environment backend selection (DMC/DMLab/Gym/MuJoCo/Robotics/Unity/Brax),
    model dimensions, replay and optimization settings, logging cadence, and
    checkpoint options consumed by `DreamerAgent`.
    """

    # Environment selection.
    # dmc: DeepMind Control Suite
    # dmlab: DeepMind Lab 3D navigation tasks
    # gym: generic Gym/Gymnasium env IDs or prebuilt env instances
    # mujoco: Gymnasium MuJoCo task IDs or native MuJoCo XML/MJB
    # robotics: Gymnasium Robotics env IDs (including legacy MuJoCo v2/v3)
    # procgen: Procgen procedurally generated benchmark games
    # unity_mlagents: Unity ML-Agents executable
    # brax: JAX/Brax continuous-control environments
    # bsuite: DeepMind Behaviour Suite diagnostic tasks
    # minecraft: DreamerV3's Minecraft Diamond (MineRL 0.4.4)
    env_backend: str = "dmc"
    env: str = "walker-walk"
    # A prebuilt environment object. Runtime-only: it is not written to the
    # config YAML or checkpoint, so a restored run must pass it again.
    env_instance: Any = field(default=None, metadata={"serialize": False})
    image_size: tuple[int, int] = (64, 64)
    gym_render_mode: str = "rgb_array"
    # Extra keyword arguments for gym.make when `env` is an id, e.g.
    # {"frameskip": 1, "repeat_action_probability": 0.25} for ALE games, whose
    # v5 ids otherwise skip 4 frames before Dreamer's action repeat.
    gym_make_kwargs: Any = None
    frame_stack: int = 1

    # DeepMind Control observations: "pixels" renders an image each step
    # (Visual Control); "state" gives the proprioceptive vector under
    # obs["state"] without rendering (Proprio Control). Dreamer V1/V2
    # encode images only, so they need "pixels".
    dmc_obs_type: str = "pixels"
    # DeepMind Lab options. dmlab_action_repeat is DMLab's frame repeat; as
    # in DreamerV3, Dreamer's action_repeat must stay 1 and time_limit is not
    # applied (levels end their own episodes). env is a level name such as
    # "explore_goal_locations_small" (DMLab-30) or a full level path.
    dmlab_action_repeat: int = 4
    # "popart" (15 actions) is the set DreamerV3 uses on DMLab-30.
    dmlab_action_set: Any = "popart"
    dmlab_observations: Any = None
    dmlab_config: Any = None
    dmlab_renderer: str = "hardware"
    # Embed the language instruction under obs["instr"]; None: language_* levels.
    dmlab_text: Any = None
    # "train" (the reference's mode for training and evaluation) plays
    # *_train for *_test levels; "eval" enables held-out levels; None neither.
    dmlab_mode: Any = "train"

    # BSuite options (action_repeat must be 1; episodes end by themselves).
    # bsuite_obs_type: "pixels" renders the observation as an
    # image, "state" gives the flat vector (DreamerV3's input), "both" both.
    # bsuite_results_dir records BSuite's CSV logs for scoring. Runs stop once
    # BSuite's episode budget for the setting is reached.
    bsuite_obs_type: str = "pixels"
    bsuite_results_dir: Any = None

    # Minecraft Diamond options (env: "diamond" or "wood"). Episodes last
    # minecraft_length steps (36000: 30 minutes at 20 Hz); action_repeat
    # must be 1 and time_limit is not applied.
    minecraft_break_speed: float = 100.0
    minecraft_length: int = 36000

    # Procgen options. Use env values like "coinrun" or "procgen-coinrun-v0".
    # Atari 100k preprocessing protocol for env_backend="atari100k": one of
    # simulusion.envs.ATARI_100K_PROTOCOLS ("atari100k" = "dreamerv3", "iris",
    # "diamond", "storm", and the "-eval" variants). Frame skip happens inside
    # the environment, so action_repeat must be 1.
    atari100k_protocol: str = "atari100k"
    procgen_distribution_mode: str = "easy"
    procgen_num_levels: int = 0
    procgen_start_level: Any = None

    # MuJoCo options. Leave mujoco_xml_path unset to auto-detect whether
    # `env` is a Gymnasium task ID or a native MJCF/MJB source.
    mujoco_xml_path: Any = None
    mujoco_xml_string: Any = None
    mujoco_binary_path: Any = None
    mujoco_camera: Any = None
    mujoco_frame_skip: int = 1
    mujoco_reset_noise_scale: float = 0.0

    # Brax options.
    brax_backend: str = "generalized"
    brax_jit: bool = True
    brax_auto_reset: bool = False
    # Suppress noisy optional MuJoCo/MJX Warp import messages emitted during
    # Brax imports. These messages are harmless when Warp is not installed
    # but can clutter logs; enable suppression by default.
    brax_suppress_warp_warnings: bool = True

    # MineDojo options. `env` is the task id (e.g. "harvest_milk"); the default
    # discrete action set covers movement, camera, attack and use, and
    # minedojo_craft_items adds one craft action per listed item.
    minedojo_craft_items: Any = ()
    minedojo_render_size: Any = None

    # Godot RL Agents options. `env` is the exported game binary, or "editor"
    # to connect to the Godot editor's Play button. The evaluation environment
    # launches its own game on godot_port + 1.
    godot_port: int = 11008
    godot_agent_index: int = 0
    godot_speedup: Any = None
    godot_show_window: bool = False
    godot_include_state: bool = True

    # Unity ML-Agents options.
    unity_file_name: Any = None
    unity_behavior_name: Any = None
    unity_worker_id: int = 0
    unity_base_port: int = 5005
    unity_no_graphics: bool = True
    unity_time_scale: float = 20.0
    unity_quality_level: int = 1

    algo: str = "Dreamerv1"
    exp_name: str = "lr1e-3"
    train: bool = True
    evaluate: bool = False
    seed: int = 1
    no_gpu: bool = False
    max_episode_length: int = 1000
    buffer_size: int = 800000
    time_limit: int = 1000
    cnn_activation_function: str = "relu"
    dense_activation_function: str = "elu"
    obs_embed_size: int = 1024
    num_units: int = 400
    deter_size: int = 200
    stoch_size: int = 30
    action_repeat: int = 2
    action_noise: float = 0.3
    total_steps: int = 5_000_000
    seed_steps: int = 5000
    update_steps: int = 100
    collect_steps: int = 1000
    batch_size: int = 50
    train_seq_len: int = 50
    imagine_horizon: int = 15
    use_disc_model: bool = False
    # KL free-nats floor. Dreamer v1 (ICLR 2020, Appendix A) does not scale the
    # KL regularizer (beta = 1) but clips it below 3 free nats, as in PlaNet.
    # The floor caps how hard the KL squeezes information out of the posterior:
    # while raw KL sits below `free_nats` the term contributes zero gradient, so
    # a floor set too low actively compresses the latent (on DMC walker-walk a
    # floor of 1.0 pinned raw KL near 1.35 nats and starved the dynamics model).
    # Low-entropy observations (e.g. Pendulum) never clear 3.0 -- lower it
    # per-experiment for those envs rather than changing this default.
    free_nats: float = 3.0
    discount: float = 0.99
    # Multiplier applied to replayed rewards before they reach the reward head.
    # Dreamer's defaults assume DMC-style per-step rewards in [0, 1]. Envs with
    # much larger magnitudes (Pendulum-v1 spans [-16.3, 0]) inflate returns,
    # value targets, and gradient norms enough that grad clipping fires on
    # nearly every update. Set e.g. reward_scale=0.125 for Pendulum-v1.
    reward_scale: float = 1.0
    td_lambda: float = 0.95
    kl_loss_coeff: float = 1.0
    kl_alpha: float = 0.8
    disc_loss_coeff: float = 10.0
    num_buckets: int = 255
    symlog_range: float = 10.0
    model_learning_rate: float = 6e-4
    actor_learning_rate: float = 8e-5
    value_learning_rate: float = 8e-5
    adam_epsilon: float = 1e-7
    # Dreamer v1 (ICLR 2020, Appendix A) scales down gradient norms exceeding
    # 100, applied to the world model, actor, and value optimizers alike.
    # World-model norms routinely reach ~10^3 on image observations because the
    # pixel NLL sums over 3x64x64 dims, so this threshold does clip the majority
    # of world-model updates -- that is the reference behaviour, not a symptom.
    # Raising it leaves the actor effectively unclipped (observed norms 70-370),
    # which makes the policy take large, high-variance steps.
    grad_clip_norm: float = 100.0
    # fp16 overflow makes GradScaler silently skip world-model and value
    # updates, and Dreamer is env-bound rather than compute-bound at these
    # model sizes, so AMP buys little. Opt in explicitly if profiling shows it
    # helps.
    use_amp: bool = False
    # CUDA throughput settings applied once at trainer construction. No-ops
    # without CUDA. `tf32` trades matmul mantissa bits for tensor-core
    # throughput; turn it off for bit-reproducible numerics work.
    perf_defaults: bool = True
    tf32: bool = True
    test: bool = False
    test_interval: int = 10000
    test_episodes: int = 10
    scalar_freq: int = 1_000
    log_video_freq: int = -1
    max_videos_to_save: int = 2
    video_format: str = "gif"  # "gif" or "mp4"
    video_fps: int = 20
    checkpoint_interval: int = 10000
    # Stop once evaluation return stops improving, rather than running the full
    # total_steps budget, which then acts as a ceiling. Off by default so
    # existing runs keep their exact length. Return, not loss: the world-model
    # loss keeps falling long after the policy stops improving.
    early_stopping: bool = False
    patience: int = 10
    min_delta: float = 1e-4
    checkpoint_path: str = ""
    restore: bool = False
    experience_replay: str = ""
    render: bool = False

    # Logging options
    enable_wandb: bool = False
    wandb_project: str = "simulusion"
    wandb_entity: str = ""
    log_dir: str = "runs"
    logdir: Any = None
    # Base directory for DreamerAgent-created relative log directories.
    # If unset, DreamerAgent uses SIMULUSION_DATA_DIR or log_dir instead of
    # writing into the package source tree.
    data_dir: Any = None
    log_level: str = "INFO"
    log_file: Any = None
    enable_tensorboard: bool = False
    enable_console_metrics: bool = True
    enable_jsonl: bool = True
    jsonl_filename: str = "metrics.jsonl"
    log_system_stats_freq: int = 1_000
    # Environment steps between logged (averaged) training metrics; 0 logs
    # every training step. The DreamerV3 benchmark presets, which train every
    # few frames, set 1000.
    log_every: int = 0
    detect_anomaly: bool = False
