#!/usr/bin/env python3
"""Score a trained DIAMOND agent in the real environment, without a display.

Plays whole episodes and prints each return and the mean. Rewards are the
game's own: not clipped, and an episode lasts until the game is over rather
than until a life is lost, unlike in training.

For the quality of the imagined frames (FID/FVD/LPIPS) use
:mod:`simulusion.inference.eval_diamond`.

Usage:
    python -m simulusion.inference.infer_diamond --checkpoint path/to/checkpoint.pt \\
                                   --game Breakout-v5 --episodes 10 --seed 0
    python -m simulusion.inference.infer_diamond --checkpoint path/to/checkpoint.pt \\
                                   --stochastic --record out.mp4
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any, Optional, Sequence

import torch

from simulusion.configs.diamond_config import DiamondConfig
from simulusion.envs.diamond_atari import make_diamond_atari_env
from simulusion.inference.play_base import init_video_recorder, resolve_checkpoint_path
from simulusion.training.train_diamond import DiamondAgent
from simulusion.utils.device import default_device_name


def load_agent(
    checkpoint: str,
    game: Optional[str] = None,
    device: Optional[str] = None,
    seed: int = 42,
) -> DiamondAgent:
    """Load a DIAMOND agent on an environment that scores the real game.

    Args:
        checkpoint: File written by ``DiamondAgent.save_checkpoint``.
        game: Atari game; ``None`` uses the one the checkpoint was trained on.
        device: Device to run on (default: cuda if available).
        seed: Seeds the environment.
    """
    path = resolve_checkpoint_path(checkpoint)
    saved = torch.load(path, map_location="cpu", weights_only=True)
    config = DiamondConfig(**saved["config"])
    config.game = game or config.game
    config.seed = seed
    config.device = device or default_device_name()

    env = make_diamond_atari_env(
        game=config.game,
        frameskip=config.frameskip,
        max_noop=config.max_noop,
        terminate_on_life_loss=False,
        reward_clip=False,
        resize=(config.obs_size, config.obs_size),
        seed=seed,
    )
    agent = DiamondAgent(config, env=env)
    trained_actions = saved["actor_critic"]["policy_head.weight"].shape[0]
    if agent.action_dim != trained_actions:
        env.close()
        raise ValueError(
            f"{config.game} has {agent.action_dim} actions, but {path} was "
            f"trained with {trained_actions}. Pass the game it was trained on."
        )
    agent.load_checkpoint(path)
    return agent


def run_infer(
    checkpoint: str,
    game: Optional[str] = None,
    episodes: int = 10,
    seed: int = 42,
    device: Optional[str] = None,
    deterministic: bool = True,
    record: Optional[str] = None,
    record_fps: int = 20,
) -> list[float]:
    """Play ``episodes`` episodes, print their returns and return them.

    ``record`` saves the frames the agent sees, all episodes in one video.
    """
    agent = load_agent(checkpoint, game, device, seed)
    torch.manual_seed(seed)
    if record is not None:
        Path(record).parent.mkdir(parents=True, exist_ok=True)
    recorder: Any = init_video_recorder(record, fps=record_fps)

    returns: list[float] = []
    try:
        for episode in range(1, episodes + 1):
            returns += agent.evaluate_episodes(
                deterministic=deterministic,
                on_frame=recorder.write_frame if recorder is not None else None,
            )
            print(f"Episode {episode}/{episodes}: return {returns[-1]:.1f}", flush=True)
    finally:
        if recorder is not None:
            recorder.close()
        agent.env.close()

    print(f"Mean return: {sum(returns) / len(returns):.1f}")
    if record is not None:
        print(f"Saved video: {record}")
    return returns


def _positive_int(value: str) -> int:
    number = int(value)
    if number < 1:
        raise argparse.ArgumentTypeError("must be >= 1")
    return number


def main(argv: Optional[Sequence[str]] = None) -> None:
    parser = argparse.ArgumentParser(
        description="Score a trained DIAMOND agent in the real environment"
    )
    parser.add_argument("--checkpoint", "-c", required=True)
    parser.add_argument(
        "--game", "-g", default=None, help="Atari game (default: the checkpoint's)"
    )
    parser.add_argument("--episodes", type=_positive_int, default=10)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--device", default=None, help="Device to run on (default: cuda if available)"
    )
    policy = parser.add_mutually_exclusive_group()
    policy.add_argument(
        "--deterministic",
        dest="deterministic",
        action="store_true",
        default=True,
        help="Take the most likely action (default)",
    )
    policy.add_argument(
        "--stochastic",
        dest="deterministic",
        action="store_false",
        help="Sample actions from the policy",
    )
    parser.add_argument(
        "--record", default=None, help="Save the episodes as a video (e.g. out.mp4)"
    )
    parser.add_argument("--record-fps", type=_positive_int, default=20)
    args = parser.parse_args(argv)
    run_infer(**vars(args))


if __name__ == "__main__":
    main()
