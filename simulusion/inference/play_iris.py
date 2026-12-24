#!/usr/bin/env python3
"""Interactively play inside a trained IRIS world model.

Two modes (toggle with TAB):
  REAL  - agent or human drives the real Atari environment
  DREAM - agent or human drives inside the Transformer's imagination, which
          continues from the last real frames

Controls:
  TAB        - toggle REAL / DREAM mode
  R          - reset episode
  Arrow keys - steer (UP / DOWN / LEFT / RIGHT)
  W/A/S/D    - steer (UP / LEFT / DOWN / RIGHT)
  SPACE / X  - FIRE
  Z          - NOOP
  Q / ESC    - quit

When no human key is pressed the actor-critic policy takes over (AGENT control).
Hold a mapped key to take control (HUMAN control). Keys for actions the game
does not have are ignored.

Usage:
    python -m simulusion.inference.play_iris --checkpoint path/to/checkpoint.pt --game ALE/Pong-v5
    python -m simulusion.inference.play_iris --checkpoint path/to/checkpoint.pt --record gameplay.mp4
"""

from __future__ import annotations

import argparse
import time
from collections import deque
from typing import Any, Optional

import cv2
import numpy as np
import torch

from simulusion.envs.ale_atari_env import make_atari_env
from simulusion.inference.play_base import (
    ACTION_NAMES,
    get_action_from_key,
    init_video_recorder,
    resolve_checkpoint_path,
)
from simulusion.inference.steppers import IRISStepper
from simulusion.models.iris_agent import IRISAgent
from simulusion.utils.device import default_device_name
from simulusion.world_model.iris import IRISTokenWorldModel

WINDOW = "IRIS Play"
DISPLAY_SIZE = 512


def make_agent_and_env(
    checkpoint: str, game: str, device: Optional[str] = None
) -> tuple[IRISAgent, Any]:
    """Load an IRIS agent and the environment settings it was trained with."""
    path = resolve_checkpoint_path(checkpoint, model_dir="checkpoints/iris")
    # The perceptual loss is only for training, and building it loads VGG.
    agent = IRISAgent.from_pretrained(
        path, device=device or default_device_name(), perceptual_weight=0.0
    )
    config = agent.config
    env = make_atari_env(
        game if "/" in game else f"ALE/{game}",
        obs_type="rgb",
        frameskip=config.action_repeat,
        repeat_action_probability=config.repeat_action_probability,
        max_episode_steps=config.max_episode_steps,
    )
    actions = int(getattr(env.action_space, "n"))
    if actions != agent.action_size:
        env.close()
        raise ValueError(
            f"{game} has {actions} actions, but {path} was trained with "
            f"{agent.action_size}. Pass the game it was trained on."
        )
    return agent, env


class IRISPlayer:
    """The real environment, the dream, and the policy watching either one.

    ``frame`` is the current RGB uint8 frame at the model's resolution.
    """

    def __init__(
        self, agent: IRISAgent, env: Any, seed: int, deterministic: bool
    ) -> None:
        self.agent = agent
        self.env = env
        self.world_model = IRISTokenWorldModel(agent)
        self.stepper = IRISStepper(
            agent, temperature=0.0 if deterministic else agent.config.eval_temperature
        )
        window = int(self.world_model.spec.max_context or 1)
        # Real frames, and the actions between them, that a dream starts from.
        self._frames: deque[np.ndarray] = deque(maxlen=window)
        self._actions: deque[int] = deque(maxlen=window)
        self.dreaming = False
        self.reset(seed)

    def reset(self, seed: Optional[int] = None) -> None:
        """Start a new real episode; a dream restarts from its first frame."""
        obs, _ = self.env.reset(seed=seed) if seed is not None else self.env.reset()
        self._frames.clear()
        self._actions.clear()
        self._frames.append(self._resize(obs))
        self._restart()

    def toggle(self) -> None:
        self.dreaming = not self.dreaming
        self._restart()

    def _restart(self) -> None:
        """Go to the last real frame, in the current mode, with a fresh policy."""
        self.reward = 0.0
        self.steps = 0
        self._policy = self.stepper.init_state()
        self.frame = self._frames[-1]
        if self.dreaming:
            frames = np.stack(self._frames)[None].transpose(0, 1, 4, 2, 3)
            actions = list(self._actions)[-(len(self._frames) - 1) :]
            self._state = self.world_model.encode(
                frames,
                torch.tensor([actions]) if len(self._frames) > 1 else None,
            )

    def _resize(self, obs: np.ndarray) -> np.ndarray:
        config = self.agent.config
        size = (config.frame_width, config.frame_height)
        return cv2.resize(np.asarray(obs), size, interpolation=cv2.INTER_LINEAR)

    def _view(self) -> torch.Tensor:
        """The current frame as the policy knows frames: decoded from tokens."""
        if self.dreaming:
            return self.world_model.decode(self._state)
        frame = torch.from_numpy(self.frame).to(self.stepper.device)
        return self.agent.reconstruct(frame.permute(2, 0, 1)[None].float() / 255.0)

    def policy_action(self) -> int:
        """Show the policy the current frame and return its action."""
        self._policy = self.stepper.observe(self._policy, self._view(), None)
        return int(self.stepper.act(self._policy).item())

    def step(self, action: int) -> bool:
        """Take ``action`` in the current mode; return whether the episode ended."""
        self.steps += 1
        if self.dreaming:
            out = self.world_model.step(self._state, torch.tensor([action]))
            self._state = out.state
            image = self.world_model.decode(self._state)[0].permute(1, 2, 0)
            self.frame = (image.cpu().numpy() * 255).astype(np.uint8)
            assert out.reward is not None and out.terminated is not None
            self.reward += float(out.reward.item())
            return bool(out.terminated.item())

        obs, reward, terminated, truncated, _ = self.env.step(action)
        self.frame = self._resize(obs)
        self._frames.append(self.frame)
        self._actions.append(action)
        self.reward += float(reward)
        return bool(terminated or truncated)

    def finish_episode(self) -> None:
        """After an ending: a new game, or the same dream from its start."""
        if self.dreaming:
            self._restart()
        else:
            self.reset()


@torch.no_grad()
def run_play(
    checkpoint: str,
    game: str = "ALE/Pong-v5",
    device: Optional[str] = None,
    seed: int = 42,
    deterministic: bool = True,
    record: Optional[str] = None,
    record_fps: int = 20,
    control: str = "assist",
) -> None:
    """Open the play window.

    ``deterministic`` takes the policy's most likely action; otherwise it is
    sampled at the config's ``eval_temperature``, as IRIS is evaluated.
    """
    agent, env = make_agent_and_env(checkpoint, game, device)
    torch.manual_seed(seed)
    player = IRISPlayer(agent, env, seed, deterministic)
    # Games number their own subset of the Atari actions, so go by name.
    names = list(env.unwrapped.get_action_meanings())

    fps_counter = 0
    fps_timer = time.time()
    fps_display = 0
    video_recorder = init_video_recorder(record, fps=record_fps)
    cv2.namedWindow(WINDOW, cv2.WINDOW_NORMAL)

    while True:
        key = cv2.waitKey(16) & 0xFF
        if key in (ord("q"), 27):
            break
        if key == ord("\t"):
            player.toggle()
            print(f"Switched to {'DREAM' if player.dreaming else 'REAL'} mode")
        if key == ord("r"):
            player.reset()
            print("Reset episode")

        pressed = get_action_from_key(key)
        name = ACTION_NAMES[pressed] if pressed is not None else None
        human_action = names.index(name) if name in names else None

        agent_action = player.policy_action()
        if control in ("human", "versus"):
            action = 0 if human_action is None else human_action
            control_mode = "HUMAN" if control == "human" else "HUMAN vs AGENT"
        elif human_action is not None:
            action, control_mode = human_action, "HUMAN"
        else:
            action, control_mode = agent_action, "AGENT"

        ended = player.step(action)

        fps_counter += 1
        if time.time() - fps_timer >= 1.0:
            fps_display = fps_counter
            fps_counter = 0
            fps_timer = time.time()

        if video_recorder is not None:
            video_recorder.write_frame(player.frame)

        display = cv2.resize(
            cv2.cvtColor(player.frame, cv2.COLOR_RGB2BGR),
            (DISPLAY_SIZE, DISPLAY_SIZE),
            interpolation=cv2.INTER_NEAREST,
        )
        info_lines = [
            f"{'DREAM' if player.dreaming else 'REAL'}  {control_mode}  "
            f"R: {player.reward:.1f}  Step: {player.steps}  FPS: {fps_display}",
            f"Action: {names[action]} ({action})"
            + (f"  |  AGENT: {names[agent_action]}" if control == "versus" else ""),
            "[TAB] toggle  [R] reset  [arrows/WASD] drive  [Q] quit",
        ]
        for i, line in enumerate(info_lines):
            cv2.putText(
                display,
                line,
                (5, 15 + i * 18),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.45,
                (0, 255, 0),
                1,
            )
        cv2.imshow(WINDOW, display)

        if ended:
            print(
                f"{'Dream' if player.dreaming else 'Episode'} finished. "
                f"Reward: {player.reward:.1f}, Steps: {player.steps}"
            )
            player.finish_episode()

    if video_recorder is not None:
        video_recorder.close()
    cv2.destroyAllWindows()
    env.close()
    print("Exited.")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Play inside a trained IRIS world model"
    )
    parser.add_argument("--checkpoint", "-c", required=True)
    parser.add_argument("--game", "-g", default="ALE/Pong-v5")
    parser.add_argument("--device", default=None)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Use stochastic policy (default: deterministic)",
    )
    parser.add_argument(
        "--record", default=None, help="Path to save gameplay video (e.g. gameplay.mp4)"
    )
    parser.add_argument(
        "--record-fps", type=int, default=20, help="FPS for recorded video"
    )
    parser.add_argument(
        "--control",
        choices=("assist", "human", "versus"),
        default="assist",
        help="assist: keys override the policy. human: you always drive. "
        "versus: you drive, the policy's action is shown as the opponent.",
    )
    parser.add_argument(
        "--versus", action="store_true", help="Shortcut for --control versus."
    )
    args = parser.parse_args()
    run_play(
        checkpoint=args.checkpoint,
        game=args.game,
        device=args.device,
        seed=args.seed,
        deterministic=not args.stochastic,
        record=args.record,
        record_fps=args.record_fps,
        control="versus" if args.versus else args.control,
    )


if __name__ == "__main__":
    main()
