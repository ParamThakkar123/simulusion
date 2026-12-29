"""Published results that Simulusion's runs are compared against.

Every number here is copied from a table of the cited paper, and each
:class:`PaperResult` names that table in ``source``, so a reader can check it.
Nothing is read off a plot.

The protocol a run must follow to count as a reproduction is read from the
code wherever the code follows the paper: the benchmark presets for DreamerV3
(:mod:`simulusion.configs.dreamer_v3_benchmarks`), and the config defaults
for IRIS, DIAMOND and LeWM, whose values ``tests/benchmarks/
test_reproductions.py`` pins to the papers' tables. Then the table and the
trainer cannot disagree about what "the paper's protocol" means. PlaNet is the exception: its defaults do not follow its paper, so its
protocol is the paper's Appendix A, written in the config's field names, and
a run on the defaults shows every difference as a deviation.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

__all__ = [
    "ALGORITHMS",
    "PAPER_RESULTS",
    "Algorithm",
    "PaperResult",
    "paper_protocol",
]


@dataclass(frozen=True)
class Algorithm:
    """A model family and the paper that introduced it."""

    key: str
    name: str
    paper: str
    url: str


#: Every model family the library implements, in display order. A family with
#: no :class:`PaperResult` still appears in the report, as experimental.
ALGORITHMS: dict[str, Algorithm] = {
    a.key: a
    for a in (
        Algorithm(
            "planet",
            "PlaNet",
            "Hafner et al., Learning Latent Dynamics for Planning from Pixels (ICML 2019)",
            "https://arxiv.org/abs/1811.04551",
        ),
        Algorithm(
            "dreamer-v1",
            "DreamerV1",
            "Hafner et al., Dream to Control (ICLR 2020)",
            "https://arxiv.org/abs/1912.01603",
        ),
        Algorithm(
            "dreamer-v2",
            "DreamerV2",
            "Hafner et al., Mastering Atari with Discrete World Models (ICLR 2021)",
            "https://arxiv.org/abs/2010.02193",
        ),
        Algorithm(
            "dreamer-v3",
            "DreamerV3",
            "Hafner et al., Mastering Diverse Domains through World Models (2023)",
            "https://arxiv.org/abs/2301.04104",
        ),
        Algorithm(
            "iris",
            "IRIS",
            "Micheli et al., Transformers are Sample-Efficient World Models (ICLR 2023)",
            "https://arxiv.org/abs/2209.00588",
        ),
        Algorithm(
            "diamond",
            "DIAMOND",
            "Alonso et al., Diffusion for World Modeling: Visual Details Matter in Atari (NeurIPS 2024)",
            "https://arxiv.org/abs/2405.12399",
        ),
        Algorithm(
            "genie",
            "Genie",
            "Bruce et al., Genie: Generative Interactive Environments (ICML 2024)",
            "https://arxiv.org/abs/2402.15391",
        ),
        Algorithm(
            "dit",
            "DiT",
            "Peebles and Xie, Scalable Diffusion Models with Transformers (ICCV 2023)",
            "https://arxiv.org/abs/2212.09748",
        ),
        Algorithm(
            "jepa",
            "I-JEPA",
            "Assran et al., Self-Supervised Learning from Images with a "
            "Joint-Embedding Predictive Architecture (CVPR 2023)",
            "https://arxiv.org/abs/2301.08243",
        ),
        Algorithm(
            "leworldmodel",
            "LeWorldModel",
            "Maes et al., LeWorldModel: Stable End-to-End Joint-Embedding "
            "Predictive Architecture from Pixels (2026)",
            "https://arxiv.org/abs/2603.19312",
        ),
    )
}


@dataclass(frozen=True)
class PaperResult:
    """One score a paper reports, and how close a run must come to match it.

    Attributes:
        algorithm: Key of :data:`ALGORITHMS`.
        benchmark: Benchmark key, as in :data:`simulusion.benchmarks.BENCHMARKS`.
        task: Task within the benchmark (``"cartpole-swingup"``, ``"boxing"``).
        metric: What ``score`` measures: ``"return"`` (episode return) or
            ``"bsuite_score"`` (BSuite's own ``analysis.score``, in [0, 1]).
        score: The paper's number.
        seeds: Seeds the paper averages ``score`` over; ``None`` when it does
            not say, in which case no run can count as reproducing it.
        source: Paper revision and table the number is copied from.
        random: Score of a random policy on the task, from the same paper where
            it reports one. Sets the default tolerance.
        std: Standard deviation across seeds, where the paper reports one.
        note: Anything a reader needs to compare fairly.
    """

    algorithm: str
    benchmark: str
    task: str
    metric: str
    score: float
    seeds: int | None
    source: str
    random: float = 0.0
    std: float | None = None
    note: str = ""

    @property
    def key(self) -> tuple[str, str, str, str]:
        return (self.algorithm, self.benchmark, self.task, self.metric)

    @property
    def tolerance(self) -> float:
        """How far below ``score`` a run may land and still match it.

        The paper's own spread across seeds when it reports one, otherwise 5%
        of the distance between a random policy and the paper's score.
        """
        if self.std is not None:
            return self.std
        return 0.05 * abs(self.score - self.random)

    def protocol(self) -> dict[str, Any]:
        """The settings a run must use to follow the paper's protocol."""
        return paper_protocol(self.algorithm, self.benchmark, self.task)


# DreamerV3: the published version (arXiv v2, April 2024), whose Table 2 the
# library's presets follow. Its first arXiv version (January 2023) used a
# different optimizer, normalization and benchmark settings, and reports
# different numbers (e.g. Atari100k Boxing 78 instead of 82).
_V3 = "DreamerV3 arXiv:2301.04104v2"
# Crafter is only in the first version, so its numbers come from there.
_V3_V1 = "DreamerV3 arXiv:2301.04104v1"

PAPER_RESULTS: tuple[PaperResult, ...] = (
    PaperResult(
        "dreamer-v3",
        "dmc-proprio",
        "cartpole-swingup",
        "return",
        score=852,
        seeds=5,
        source=f"{_V3}, Table 11",
    ),
    *(
        PaperResult(
            "dreamer-v3",
            "dmc-proprio",
            task,
            "return",
            score=score,
            seeds=5,
            source=f"{_V3}, Table 11",
        )
        for task, score in (
            ("walker-walk", 936),
            ("cheetah-run", 614),
            ("reacher-easy", 954),
        )
    ),
    PaperResult(
        "dreamer-v3",
        "dmc-visual",
        "cartpole-swingup",
        "return",
        score=861,
        seeds=5,
        source=f"{_V3}, Table 12",
    ),
    PaperResult(
        "dreamer-v3",
        "atari100k",
        "boxing",
        "return",
        score=82,
        seeds=5,
        random=0,
        source=f"{_V3}, Table 9",
    ),
    PaperResult(
        "dreamer-v3",
        "crafter",
        "reward",
        "return",
        score=11.7,
        seeds=None,
        std=1.9,
        random=2.1,
        source=f"{_V3_V1}, Table M.1",
        note=(
            "Crafter is not in the published version; this is the first "
            "arXiv version's number, from its own (different) algorithm and "
            "settings. That version states neither its seed count for "
            "Crafter nor what the 1.9 after the score measures."
        ),
    ),
    PaperResult(
        "dreamer-v3",
        "bsuite",
        "bandit",
        "bsuite_score",
        score=0.96,
        seeds=10,
        random=0.00,
        source=f"{_V3}, Table 13",
        note="The paper averages over every setting of the environment.",
    ),
    PaperResult(
        "dreamer-v3",
        "bsuite",
        "memory_len",
        "bsuite_score",
        score=0.65,
        seeds=10,
        random=0.00,
        source=f"{_V3}, Table 13",
        note="The paper averages over every setting of the environment.",
    ),
    PaperResult(
        "dreamer-v3",
        "bsuite",
        "mnist",
        "bsuite_score",
        score=0.61,
        seeds=10,
        random=0.05,
        source=f"{_V3}, Table 13",
        note="The paper averages over every setting of the environment.",
    ),
    PaperResult(
        "dreamer-v3",
        "bsuite",
        "umbrella_length",
        "bsuite_score",
        score=0.78,
        seeds=10,
        random=0.00,
        source=f"{_V3}, Table 13",
        note="The paper averages over every setting of the environment.",
    ),
    # PlaNet: final performance after 1,000 episodes (1M environment steps)
    # from 64x64 pixels, mean over 5 seeds and 10 trajectories each.
    *(
        PaperResult(
            "planet",
            "dmc-visual",
            task,
            "return",
            score=score,
            seeds=5,
            source="PlaNet arXiv:1811.04551v5, Table 1",
        )
        for task, score in (
            ("cartpole-swingup", 821),
            ("reacher-easy", 832),
            ("cheetah-run", 662),
            ("finger-spin", 700),
            ("cup-catch", 930),
            ("walker-walk", 951),
        )
    ),
    # IRIS and DIAMOND: Atari100k, mean over 5 seeds; IRIS averages 100
    # episodes collected at the end of training (Sec. 3.2). Random scores are
    # the same table's.
    *(
        PaperResult(
            "iris",
            "atari100k",
            game,
            "return",
            score=score,
            seeds=5,
            random=random,
            source="IRIS arXiv:2209.00588v2, Table 1",
        )
        for game, score, random in (
            ("boxing", 70.1, 0.1),
            ("pong", 14.6, -20.7),
            ("breakout", 83.7, 1.7),
        )
    ),
    *(
        PaperResult(
            "diamond",
            "atari100k",
            game,
            "return",
            score=score,
            seeds=5,
            random=random,
            source="DIAMOND arXiv:2405.12399v2, Table 1",
        )
        for game, score, random in (
            ("boxing", 86.9, 0.1),
            ("pong", 20.4, -20.7),
            ("breakout", 132.5, 1.7),
        )
    ),
    PaperResult(
        "leworldmodel",
        "pusht",
        "goal-reaching",
        "success_rate",
        score=96.0,
        seeds=3,
        std=2.83,
        random=2.0,
        source="LeWorldModel arXiv:2603.19312v2, Table 5 (random: Fig. 6)",
        note=(
            "Success rate in percent over the same 50 start-goal pairs for "
            "each of 3 training seeds; goals 25 steps ahead, 50-step budget. "
            "The paper trains on DINO-WM's 20,000 expert Push-T episodes, in "
            "that work's simulator."
        ),
    ),
)


def paper_protocol(
    algorithm: str, benchmark: str, task: str | None = None
) -> dict[str, Any]:
    """The settings ``algorithm``'s paper used on ``benchmark``.

    Each key is a setting a recorded run names in its ``settings``, so a run
    that differs on one shows the difference as a deviation. ``env_steps`` is
    the budget in environment frames, action repeat included, for every
    family. ``task`` matters only where the paper varies a setting per task
    (PlaNet's action repeat).

    Raises:
        KeyError: The family has no recorded protocol, or none on ``benchmark``.
    """
    if algorithm not in _PROTOCOLS:
        raise KeyError(f"no paper protocol recorded for {algorithm!r}")
    return _PROTOCOLS[algorithm](benchmark, task)


def _dreamer_v3_protocol(benchmark: str, task: str | None) -> dict[str, Any]:
    """DreamerV3's Table 2, from the presets the training code uses.

    Keys: ``env_steps``, ``action_repeat``, ``env_instances``, every config
    field the preset fixes (``replay_ratio``, ``model_size``), and for BSuite
    ``bsuite_settings="all"`` (the score covers every setting).
    """
    from simulusion.configs.dreamer_v3_benchmarks import BENCHMARKS

    spec = BENCHMARKS[benchmark]
    protocol: dict[str, Any] = {
        "env_steps": spec.env_steps,
        "action_repeat": spec.action_repeat,
        "env_instances": spec.env_instances,
        **dict(spec.config),
    }
    if benchmark == "bsuite":
        protocol["bsuite_settings"] = "all"
    return protocol


#: LeWM's training data per goal-reaching benchmark (App. E). Not a preset:
#: the library cannot ship the datasets, so a run records which it used.
_LEWM_DATASETS = {
    "pusht": "DINO-WM expert episodes (20,000)",
    "two_room": "noisy door-seeking heuristic (10,000 episodes)",
    "cube": "OGBench data-collection heuristic (10,000 episodes)",
    "reacher_goal": "Soft Actor-Critic policy (10,000 episodes)",
}


#: PlaNet's action repeat per domain (App. A); every other setting is shared.
_PLANET_ACTION_REPEAT = {
    "cartpole": 8,
    "reacher": 4,
    "cheetah": 4,
    "finger": 2,
    "cup": 4,
    "walker": 2,
}


def _planet_protocol(benchmark: str, task: str | None) -> dict[str, Any]:
    """PlaNet's Appendix A, in :class:`PlanetConfig`'s field names.

    Written out rather than read from the config: the library's defaults
    differ from the paper (planning horizon 20, batch 32, one warm-up episode,
    learning rate 3e-4 with a step schedule, a replay of 100 episodes), and
    the settings with no config field (learning rate, exploration noise,
    collect interval, free nats) are listed too, so a run that cannot set
    them shows them as deviations instead of passing silently. 1,000 episodes
    of 1,000 steps make the 1M ``env_steps`` (Table 1).
    """
    if benchmark != "dmc-visual":
        raise KeyError(f"no PlaNet protocol for {benchmark!r}")
    domain = (task or "").split("-")[0]
    if domain not in _PLANET_ACTION_REPEAT:
        raise KeyError(f"PlaNet's paper has no task {task!r}")
    return {
        "env_steps": 1_000_000,
        "action_repeats": _PLANET_ACTION_REPEAT[domain],
        "bit_depth": 5,
        "state_size": 200,
        "latent_size": 30,
        "planning_horizon": 12,
        "num_iterations": 10,
        "num_candidates": 1000,
        "top_candidates": 100,
        "warmup_episodes": 5,
        "batch_size": 50,
        "chunk_length": 50,
        "learning_rate": 1e-3,
        "free_nats": 3.0,
        "exploration_noise": 0.3,
        "collect_interval": 100,
    }


def _atari100k(benchmark: str, family: str) -> None:
    if benchmark != "atari100k":
        raise KeyError(f"no {family} protocol for {benchmark!r}")


def _iris_protocol(benchmark: str, task: str | None) -> dict[str, Any]:
    """IRIS's Appendix A, from the :class:`IRISConfig` defaults.

    Tables 5-6; ``test_reproductions.py`` pins each value. 500 collection
    epochs of 200 agent steps at frameskip 4 make the 400K frames; the score
    is the mean over 100 episodes at the end of training (Sec. 3.2).
    """
    from simulusion.configs.iris_config import IRISConfig

    _atari100k(benchmark, "IRIS")
    c = IRISConfig()
    return {
        "env_steps": c.max_env_steps * c.action_repeat,
        "action_repeat": c.action_repeat,
        "repeat_action_probability": c.repeat_action_probability,
        "total_epochs": c.total_epochs,
        "collection_epochs": c.collection_epochs,
        "env_steps_per_epoch": c.env_steps_per_epoch,
        "tokens_per_frame": c.tokens_per_frame,
        "imagination_horizon": c.imagination_horizon,
        "eval_episodes": c.eval_episodes,
    }


def _diamond_protocol(benchmark: str, task: str | None) -> dict[str, Any]:
    """DIAMOND's Tables 2-3, from the :class:`DiamondConfig` defaults.

    ``test_reproductions.py`` pins each value to the paper. 1,000 epochs of
    100 agent steps at frameskip 4 make the 400K frames. ``model_preset`` is
    ``"none"`` when no hardware preset (``"small"``, ...) shrinks the network.
    """
    from simulusion.configs.diamond_config import DiamondConfig

    _atari100k(benchmark, "DIAMOND")
    c = DiamondConfig()
    return {
        "env_steps": c.num_epochs * c.environment_steps_per_epoch * c.frameskip,
        "frameskip": c.frameskip,
        "model_preset": c.preset or "none",
        "num_epochs": c.num_epochs,
        "environment_steps_per_epoch": c.environment_steps_per_epoch,
        "training_steps_per_epoch": c.training_steps_per_epoch,
        "batch_size": c.batch_size,
        "num_sampling_steps": c.num_sampling_steps,
        "imagination_horizon": c.imagination_horizon,
        "max_noop": c.max_noop,
        "terminate_on_life_loss": c.terminate_on_life_loss,
    }


def _lewm_protocol(benchmark: str, task: str | None = None) -> dict[str, Any]:
    """LeWM's training and planning settings, from the defaults the code uses.

    ``LeWMConfig`` and the task's data defaults give training (App. D, E);
    :data:`~simulusion.benchmarks.goal_reaching.GOAL_REACHING` and
    :class:`~simulusion.agents.planning.GoalCEMPlanner` give evaluation
    (App. D, F.1). Push-T plans with 30 CEM iterations, the others with 10.
    """
    from simulusion.agents.planning import GoalCEMPlanner
    from simulusion.benchmarks.goal_reaching import GOAL_REACHING
    from simulusion.configs.lewm_config import LeWMConfig
    from simulusion.training.tasks.lewm import LeWMTaskConfig

    if benchmark not in GOAL_REACHING:
        raise KeyError(f"no LeWM protocol for {benchmark!r}")
    model, data = LeWMConfig(), LeWMTaskConfig().data
    setup, cem = GOAL_REACHING[benchmark], GoalCEMPlanner()
    return {
        "dataset": _LEWM_DATASETS[benchmark],
        "batch_size": data.batch_size,
        "epochs": model.epochs,
        "img_size": model.img_size,
        "frameskip": model.frameskip,
        "history_size": 1 if benchmark == "two_room" else model.history_size,
        "sigreg_weight": model.sigreg_weight,
        "cem_samples": cem.candidates,
        "cem_elites": cem.elites,
        "cem_iterations": cem.iterations if benchmark == "pusht" else 10,
        "horizon": cem.horizon,
        "goal_offset": setup.goal_offset,
        "budget": setup.budget,
        "trials": setup.trials,
    }


#: Each family's protocol, by algorithm key: ``(benchmark, task) -> settings``.
_PROTOCOLS: dict[str, Callable[[str, str | None], dict[str, Any]]] = {
    "planet": _planet_protocol,
    "dreamer-v3": _dreamer_v3_protocol,
    "iris": _iris_protocol,
    "diamond": _diamond_protocol,
    "leworldmodel": _lewm_protocol,
}
