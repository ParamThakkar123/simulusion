"""Evaluate a trained LeWorldModel on Push-T: the paper's Push-T experiments.

LeWorldModel (Maes et al., 2026) on Push-T, with Simulusion's components:

* ``plan``: goal reaching (Fig. 6). Start in a logged state, reach the state
  25 steps later in the same episode within 50 steps; CEM with 300 samples,
  30 elites, 30 iterations, horizon 5, the whole plan executed before
  replanning, from a history of 3 frames (App. D, F.1). 50 trials. A random
  agent is scored on the same trials as the floor.
* ``timing``: seconds per full plan (Fig. 3), averaged over 50 plans.
* ``probe``: linear and MLP probes from a frame's embedding to the agent
  position, block position and block angle (Tab. 1), trained on held-out
  episodes and scored on others.
* ``voe``: violation of expectation (Fig. 10). Trajectories of the
  block-pushing policy, replayed three times: unperturbed, with the block's
  colour changed, and with agent and block teleported, both at the same
  step. Surprise is compared with a paired t-test.

.. code-block:: bash

    python demos/lewm_pusht_eval.py --model runs/lewm-pusht/world_model \\
        --data data/pusht_eval --out runs/lewm-pusht/eval.json

``--data`` is an episode folder the model did not train on (collected with
``simulusion.data.collect.collect_goal_episodes("pusht", ...)``).
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

FRAMESKIP = 5


def load(path: str) -> Any:
    from simulusion.world_model import load_world_model

    device = "cuda" if torch.cuda.is_available() else "cpu"
    return load_world_model(path, device=device)


def planner() -> Any:
    from simulusion.agents.planning import GoalCEMPlanner

    # App. D: 300 samples, 30 elites, 30 iterations on Push-T, horizon 5.
    return GoalCEMPlanner(horizon=5, candidates=300, iterations=30, elites=30)


def run_plan(wm: Any, data: str, trials: int, seed: int) -> dict[str, Any]:
    from simulusion.agents.planning import GoalPlanningAgent
    from simulusion.benchmarks.goal_reaching import RandomGoalAgent, run_goal_reaching
    from simulusion.envs.pusht import PushTEnv

    env = PushTEnv(size=224, max_episode_steps=None, seed=seed)
    agent = GoalPlanningAgent(wm, planner=planner(), frameskip=FRAMESKIP)
    start = time.time()

    def progress(i: int, n: int, ok: bool) -> None:
        print(f"  trial {i}/{n}: {'success' if ok else 'fail'}", flush=True)

    result = run_goal_reaching(
        "pusht", agent, data, trials=trials, seed=seed, env=env, progress=progress
    )
    random = run_goal_reaching(
        "pusht",
        RandomGoalAgent(env.action_space, seed=seed),
        data,
        trials=trials,
        seed=seed,
        env=env,
    )
    return {
        "success_rate": result.success_rate,
        "successes": [bool(s) for s in result.successes],
        "random_success_rate": random.success_rate,
        "trials": trials,
        "seed": seed,
        "seconds": time.time() - start,
    }


def run_timing(wm: Any, data: str, n: int = 50) -> dict[str, Any]:
    from simulusion.data.folder import EpisodeFolder

    episode = EpisodeFolder(data)[0]
    frames = np.asarray(episode.frames)
    plan = planner()
    times = []
    for i in range(n + 3):
        state = wm.encode(frames[(i * 3) % len(frames)])
        goal = wm.encode_goal(frames[(i * 3 + 25) % len(frames)])
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        t = time.perf_counter()
        plan.plan(wm, state, goal)
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        if i >= 3:  # warm-up
            times.append(time.perf_counter() - t)
    return {
        "seconds_mean": float(np.mean(times)),
        "seconds_std": float(np.std(times)),
        "plans": n,
        "device": torch.cuda.get_device_name() if torch.cuda.is_available() else "cpu",
    }


def run_probe(wm: Any, data: str, train_eps: int, test_eps: int) -> dict[str, Any]:
    from simulusion.benchmarks.latent_physics import fit_probe, latent_dataset
    from simulusion.data.folder import EpisodeFolder

    folder = EpisodeFolder(data)
    if len(folder) < train_eps + test_eps:
        raise ValueError(f"Need {train_eps + test_eps} episodes, have {len(folder)}.")
    targets = {
        "agent_location": slice(0, 2),
        "block_location": slice(2, 4),
        "block_angle": 4,
    }
    train = [folder[i] for i in range(train_eps)]
    test = [folder[len(folder) - 1 - i] for i in range(test_eps)]
    xtr, ytr = latent_dataset(wm, train, targets, every=4)
    xte, yte = latent_dataset(wm, test, targets, every=4)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    out: dict[str, Any] = {"train_frames": len(xtr), "test_frames": len(xte)}
    for name in targets:
        out[name] = {
            kind: fit_probe(
                xtr, ytr[name], xte, yte[name], kind=kind, device=device
            ).to_json()
            for kind in ("linear", "mlp")
        }
        print(f"  {name}: {out[name]}", flush=True)
    return out


def _perturb(env: Any, kind: str, rng: np.random.Generator) -> None:
    """Recolour the block, or teleport agent and block to random poses."""
    if kind == "color":
        env.block_color = (220, 20, 60)
    elif kind == "teleport":
        state = env.get_state()
        state[0:2] = rng.uniform(50.0, 450.0, 2)
        state[2:4] = rng.uniform(100.0, 400.0, 2)
        state[4] = rng.uniform(-math.pi, math.pi)
        state[5:] = 0.0
        env.set_state(state)


def _trajectory(seed: int, length: int) -> tuple[np.ndarray, np.ndarray]:
    """Frames ``(length, 3, H, W)`` and actions of the block-pushing policy."""
    from simulusion.envs.goal_policies import BlockPusher
    from simulusion.envs.pusht import PushTEnv

    env = PushTEnv(size=224, max_episode_steps=None, seed=seed)
    obs = env.reset(seed=seed)
    policy = BlockPusher(seed=seed)
    policy.reset(env)
    frames, actions = [obs["image"]], []
    for _ in range(length - 1):
        action = policy(env, obs)
        obs = env.step(action)[0]
        frames.append(obs["image"])
        actions.append(action)
    return np.stack(frames), np.stack(actions)


def _replay(seed: int, actions: np.ndarray, perturb_at: int, kind: str) -> np.ndarray:
    """Replay ``actions``, perturbing just before action ``perturb_at - 1``.

    Frame ``perturb_at`` is then the first to show the perturbation.
    """
    from simulusion.envs.pusht import PushTEnv

    env = PushTEnv(size=224, max_episode_steps=None, seed=seed)
    frames = [env.reset(seed=seed)["image"]]
    rng = np.random.default_rng(seed + 12345)
    for i, action in enumerate(actions):
        if i == perturb_at - 1:
            _perturb(env, kind, rng)
        frames.append(env.step(action)[0]["image"])
    return np.stack(frames)


def run_voe(wm: Any, n: int, length: int = 90, perturb_at: int = 45) -> dict[str, Any]:
    from scipy import stats

    from simulusion.benchmarks.latent_physics import surprise_trace

    traces: dict[str, list[np.ndarray]] = {"none": [], "color": [], "teleport": []}
    for i in range(n):
        frames0, actions = _trajectory(i, length)
        for kind in traces:
            # Replaying the unperturbed run's actions keeps the variants paired.
            frames = (
                frames0 if kind == "none" else _replay(i, actions, perturb_at, kind)
            )
            traces[kind].append(
                surprise_trace(wm, frames, actions, frameskip=FRAMESKIP)
            )
    # Frames whose prediction straddles the perturbation: context before it,
    # target at or after it.
    window = slice(perturb_at, perturb_at + FRAMESKIP)
    peak = {k: np.array([np.nanmax(t[window]) for t in v]) for k, v in traces.items()}
    out: dict[str, Any] = {
        "trajectories": n,
        "length": length,
        "perturb_at": perturb_at,
    }
    for kind in ("color", "teleport"):
        test = stats.ttest_rel(peak[kind], peak["none"], alternative="greater")
        out[kind] = {
            "peak_mean": float(peak[kind].mean()),
            "unperturbed_peak_mean": float(peak["none"].mean()),
            "t": float(test.statistic),
            "p": float(test.pvalue),
        }
        print(f"  {kind}: {out[kind]}", flush=True)
    out["mean_trace"] = {
        k: [None if np.isnan(x) else float(x) for x in np.nanmean(np.stack(v), 0)]
        for k, v in traces.items()
    }
    return out


def main() -> None:
    parser = argparse.ArgumentParser(description=(__doc__ or "").split("\n")[0])
    parser.add_argument("--model", required=True, help="Exported lewm world model.")
    parser.add_argument("--data", required=True, help="Held-out Push-T episodes.")
    parser.add_argument("--out", required=True, help="JSON file for the results.")
    parser.add_argument("--only", default="plan,timing,probe,voe")
    parser.add_argument("--trials", type=int, default=50)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--probe-train", type=int, default=400)
    parser.add_argument("--probe-test", type=int, default=100)
    parser.add_argument("--voe-trajectories", type=int, default=50)
    args = parser.parse_args()

    wm = load(args.model)
    out_path = Path(args.out)
    results: dict[str, Any] = (
        json.loads(out_path.read_text()) if out_path.exists() else {}
    )
    for part in args.only.split(","):
        print(f"[{part}]", flush=True)
        if part == "plan":
            results["plan"] = run_plan(wm, args.data, args.trials, args.seed)
        elif part == "timing":
            results["timing"] = run_timing(wm, args.data)
        elif part == "probe":
            results["probe"] = run_probe(
                wm, args.data, args.probe_train, args.probe_test
            )
        elif part == "voe":
            results["voe"] = run_voe(wm, args.voe_trajectories)
        else:
            raise SystemExit(f"Unknown part '{part}'.")
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(results, indent=2))
    print(json.dumps({k: v for k, v in results.items() if k != "voe"}, indent=2)[:2000])


if __name__ == "__main__":
    main()
