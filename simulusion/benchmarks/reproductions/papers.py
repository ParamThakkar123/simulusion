"""Published results that Simulusion's runs are compared against.

Every number here is copied from a table of the cited paper, and each
:class:`PaperResult` names that table in ``source``, so a reader can check it.
Nothing is read off a plot.

The protocol a run must follow to count as a reproduction is not repeated
here: it comes from the benchmark presets the training code itself uses
(:mod:`simulusion.configs.dreamer_v3_benchmarks` for DreamerV3), so the table
and the trainer can never disagree about what "the paper's protocol" means.
"""

from __future__ import annotations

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
        return paper_protocol(self.algorithm, self.benchmark)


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


def paper_protocol(algorithm: str, benchmark: str) -> dict[str, Any]:
    """The settings ``algorithm``'s paper used on ``benchmark``.

    Read from the presets the training code uses, so it cannot drift from
    them. Keys: ``env_steps``, ``action_repeat``, ``env_instances``, every
    config field the preset fixes (``replay_ratio``, ``model_size``), and for
    BSuite ``bsuite_settings="all"`` (the score covers every setting).
    """
    if algorithm == "leworldmodel":
        return _lewm_protocol(benchmark)
    if algorithm != "dreamer-v3":
        raise KeyError(f"no paper protocol recorded for {algorithm!r}")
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


def _lewm_protocol(benchmark: str) -> dict[str, Any]:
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
