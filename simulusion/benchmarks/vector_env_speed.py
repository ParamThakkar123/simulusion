"""Throughput of :class:`~simulusion.envs.vector_env.TorchVectorizedEnv`.

Steps one environment in this process, then the same environment vectorized
with one worker process per environment, and compares environment steps per
second::

    python scripts/benchmark_vector_env_speed.py --env CartPole-v1 --num-envs 1 2 4 8

Environments come from :func:`simulusion.make_env`, so they return the 64x64
image observations ``TorchVectorizedEnv`` batches. Only steps of unfinished
episodes count: a finished environment in a batch idles until the whole batch
is reset, which costs throughput in real rollouts too. Creating environments
and starting workers is not timed; resets during the run are.
"""

from __future__ import annotations

import argparse
import functools
import json
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Optional, Sequence

import numpy as np
import torch

from simulusion.envs.vector_env import TorchVectorizedEnv


@dataclass(frozen=True)
class SpeedResult:
    """One timed run: ``steps`` real environment steps in ``seconds``."""

    name: str
    num_envs: int
    steps: int
    seconds: float

    @property
    def steps_per_second(self) -> float:
        return self.steps / self.seconds


def time_single_env(env: Any, steps: int) -> tuple[int, float]:
    """Take ``steps`` random steps; return them and the seconds they took."""
    env.reset()
    done = False
    start = time.perf_counter()
    for _ in range(steps):
        if done:
            env.reset()
        _, _, done, _ = env.step(env.action_space.sample())
    return steps, time.perf_counter() - start


def time_vector_env(vec_env: Any, steps: int) -> tuple[int, float]:
    """Take ``steps`` random batched steps; return real env steps and seconds."""
    vec_env.reset_batch()
    done = torch.zeros(vec_env.total_envs, dtype=torch.bool)
    counted = 0
    start = time.perf_counter()
    for step in range(steps):
        actions = np.stack(
            [vec_env.action_space.sample() for _ in range(vec_env.total_envs)]
        )
        counted += int((~done).sum())
        done = vec_env.step_batch(torch.from_numpy(actions))["done"]
        if bool(done.all()) and step + 1 < steps:
            vec_env.reset_batch()
            done = torch.zeros_like(done)
    return counted, time.perf_counter() - start


def run_benchmark(
    env_factory: Callable[[], Any],
    num_envs: Sequence[int] = (1, 2, 4, 8),
    steps: int = 500,
    seed: int = 0,
) -> list[SpeedResult]:
    """Time a single environment, then each size in ``num_envs``.

    Args:
        env_factory: Creates one environment; picklable, as workers call it.
        num_envs: Vector sizes to time, one worker process per environment.
        steps: Steps per environment in every run.
        seed: Base seed of the vectorized environments.
    """
    env = env_factory()
    try:
        results = [SpeedResult("single env", 1, *time_single_env(env, steps))]
    finally:
        env.close()
    for count in num_envs:
        vec_env: Any = TorchVectorizedEnv(
            env_factory, num_workers=count, envs_per_worker=1, seed=seed
        )
        try:
            timing = time_vector_env(vec_env, steps)
        finally:
            vec_env.close()
        results.append(SpeedResult("vectorized", count, *timing))
    return results


def format_table(results: Sequence[SpeedResult]) -> str:
    """The results as text; speedups are over the first one."""
    baseline = results[0].steps_per_second
    lines = [f"{'':<12}{'envs':>6}{'steps/s':>12}{'speedup':>10}"]
    for r in results:
        speedup = f"{r.steps_per_second / baseline:.2f}x"
        lines.append(
            f"{r.name:<12}{r.num_envs:>6}{r.steps_per_second:>12,.0f}{speedup:>10}"
        )
    return "\n".join(lines)


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Compare TorchVectorizedEnv's throughput with a single env"
    )
    parser.add_argument("--env", default="CartPole-v1", help="Environment id")
    parser.add_argument(
        "--backend", default="gym", help="simulusion.make_env backend (default: gym)"
    )
    parser.add_argument(
        "--num-envs",
        type=_positive_int,
        nargs="+",
        default=[1, 2, 4, 8],
        help="Vector sizes to time, one worker process each (default: 1 2 4 8)",
    )
    parser.add_argument(
        "--steps", type=_positive_int, default=500, help="Steps per env (default: 500)"
    )
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, help="Also write the results as JSON")
    args = parser.parse_args(argv)

    from simulusion import make_env

    factory = functools.partial(make_env, args.env, backend=args.backend)
    results = run_benchmark(factory, args.num_envs, args.steps, args.seed)
    print(f"{args.env}, {args.steps} steps per env")
    print(format_table(results))

    if args.out is not None:
        baseline = results[0].steps_per_second
        rows = [
            {
                **asdict(r),
                "steps_per_second": r.steps_per_second,
                "speedup": r.steps_per_second / baseline,
            }
            for r in results
        ]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps({"env": args.env, "results": rows}, indent=2))
        print(f"Wrote {args.out}")


if __name__ == "__main__":
    main()
