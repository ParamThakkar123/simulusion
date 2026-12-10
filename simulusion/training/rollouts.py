"""Record what a world model imagines next to what really happened.

At every evaluation the trainer takes a few real clips, shows the world model
the first frames, replays the clip's actions, and lets it imagine the rest
open loop. The result goes to ``<run>/rollouts/step_<progress>/``::

    rollout.json      # context, actions, rewards, PSNR at every imagined step
    0_real.png        # clip 0's real frames, tiled left to right, top to bottom
    0_model.png       # its imagined frames (the horizon only), tiled the same way

PSNR is also computed for a *copy baseline* that repeats the last context
frame. In scenes where little moves, a high PSNR says nothing by itself; a
model that has learned the dynamics beats the copy.
"""

from __future__ import annotations

import json
import logging
import random
import shutil
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Mapping, Optional

import numpy as np
import torch
import torch.nn as nn

from simulusion.world_model.protocol import ActionSpec, WorldModel

logger = logging.getLogger(__name__)

ROLLOUT_DIR = "rollouts"
ROLLOUT_NAME = "rollout.json"
#: Context frames given to the model, when its family does not need more.
CONTEXT_FRAMES = 5
#: Widest sprite sheet written, in pixels.
_SHEET_WIDTH = 4096

#: A batch of real clips: ``frames`` (B, L, C, H, W) uint8 and, when known,
#: ``actions`` (B, L-1[, A]) and ``rewards`` (B, L-1); ``source`` says where
#: they came from (``"validation"`` or ``"replay"``).
Clips = Mapping[str, Any]


def recent_windows(
    boundary: np.ndarray, position: int, full: bool, count: int, length: int
) -> np.ndarray:
    """Row indices ``(n, length)`` of the newest windows in a ring buffer.

    Args:
        boundary: Per row, whether the episode ended after it.
        position: The next row to be written.
        full: Whether the buffer has wrapped.
        count: At most this many windows, newest first, not overlapping.
        length: Rows per window. Only its last row may end an episode.
    """
    rows = np.arange(position)
    if full:
        rows = (np.arange(len(boundary)) + position) % len(boundary)
    ends = np.asarray(boundary)[rows] > 0
    windows: list[np.ndarray] = []
    start = len(rows) - length
    while start >= 0 and len(windows) < count:
        inside = np.flatnonzero(ends[start : start + length - 1])
        if len(inside):
            # End the window on that boundary instead.
            start = start + int(inside[-1]) - length + 1
            continue
        windows.append(rows[start : start + length])
        start -= length
    return np.stack(windows) if windows else np.zeros((0, length), dtype=int)


def validation_clips(loader: Any, count: int, length: int) -> Optional[Clips]:
    """Clips spread evenly over a held-out set, the same ones at every call."""
    from simulusion.data.sequence import SequenceDataset, collate_sequences

    dataset = getattr(loader, "dataset", None)
    if not isinstance(dataset, SequenceDataset):
        return None
    picks = np.unique(np.linspace(0, len(dataset) - 1, count).astype(int))
    batch: dict[str, Any] = dict(collate_sequences([dataset[int(i)] for i in picks]))
    batch["frames"] = batch["frames"][:, :length]
    for key in ("actions", "rewards"):
        if key in batch:
            batch[key] = batch[key][:, : length - 1]
    batch["source"] = "validation"
    return batch


def record_rollout(
    model: WorldModel,
    clips: Clips,
    run_dir: str | Path,
    step: int,
    *,
    unit: str = "steps",
    context: int = CONTEXT_FRAMES,
    horizon: int = 30,
) -> dict[str, float]:
    """Imagine ``clips`` open loop, write the comparison, return its metrics.

    Returns ``psnr`` and ``psnr_copy`` (mean over the horizon), ``psnr_last``
    (the final imagined step) and, with a reward head, ``reward_mae``.
    """
    frames = _frames(model, clips["frames"])
    available = frames.shape[1]
    context = max(model.spec.context_frames, min(context, available // 2), 1)
    horizon = min(horizon, available - context)
    if horizon < 1:
        raise ValueError(
            f"Clips of {available} frames leave nothing to imagine after "
            f"{context} context frames."
        )
    frames = frames[:, : context + horizon]
    actions = _actions(model, clips.get("actions"), frames)
    clipped = _clipped_fraction(model.spec.action, actions)
    out = model.rollout(
        model.encode(frames[:, :context], actions[:, : context - 1]),
        actions[:, context - 1 :],
    )
    assert out.frames is not None
    target = frames[:, context:]
    psnr = _psnr(out.frames.to(target.device), target)
    copy = _psnr(frames[:, context - 1 : context].expand_as(target), target)

    rewards = clips.get("rewards")
    real_reward = None
    if rewards is not None:
        real_reward = torch.as_tensor(rewards).float().cpu()[:, : context + horizon - 1]
    model_reward = out.rewards.float().cpu() if out.rewards is not None else None

    record: dict[str, Any] = {
        "version": 1,
        "step": int(step),
        "unit": unit,
        "time": time.time(),
        "family": model.spec.family,
        "source": str(clips.get("source", "")),
        "context": context,
        "horizon": horizon,
        "frame": [int(frames.shape[-2]), int(frames.shape[-1])],
        "action": {
            "kind": model.spec.action.kind,
            "n": model.spec.action.n,
            "latent": model.spec.action.latent,
            "low": model.spec.action.low,
            "high": model.spec.action.high,
        },
        "actions_clipped": clipped,
        "psnr": _floats(psnr.mean(0)),
        "psnr_copy": _floats(copy.mean(0)),
        "clips": [],
    }
    root = Path(run_dir) / ROLLOUT_DIR
    target_dir = root / f"step_{int(step):08d}"
    staging = root / f".tmp_{target_dir.name}"
    shutil.rmtree(staging, ignore_errors=True)
    staging.mkdir(parents=True)
    for i in range(frames.shape[0]):
        columns = _write_sheet(staging / f"{i}_real.png", frames[i])
        _write_sheet(staging / f"{i}_model.png", out.frames[i])
        record["clips"].append(
            {
                "real": f"{i}_real.png",
                "model": f"{i}_model.png",
                "columns": columns,
                "actions": _floats(actions[i]),
                "reward_real": None if real_reward is None else _floats(real_reward[i]),
                "reward_model": (
                    None if model_reward is None else _floats(model_reward[i])
                ),
                "psnr": _floats(psnr[i]),
                "psnr_copy": _floats(copy[i]),
            }
        )
    (staging / ROLLOUT_NAME).write_text(json.dumps(record) + "\n", encoding="utf-8")
    shutil.rmtree(target_dir, ignore_errors=True)
    staging.rename(target_dir)

    metrics = {
        "psnr": float(psnr.mean()),
        "psnr_last": float(psnr[:, -1].mean()),
        "psnr_copy": float(copy.mean()),
    }
    if real_reward is not None and model_reward is not None:
        error = (model_reward - real_reward[:, context - 1 :]).abs().mean()
        metrics["reward_mae"] = float(error)
    return metrics


@contextmanager
def undisturbed(owner: Any) -> Iterator[None]:
    """Leave training exactly as it was: random state and train/eval modes.

    ``owner`` is the task; every module it holds, directly or one or two
    objects down, gets its mode back.
    """
    modules = {
        id(m): (m, m.training) for root in _modules(owner) for m in root.modules()
    }
    python_state, numpy_state = random.getstate(), np.random.get_state()
    devices = (
        list(range(torch.cuda.device_count())) if torch.cuda.is_available() else []
    )
    try:
        with torch.random.fork_rng(devices=devices):
            yield
    finally:
        random.setstate(python_state)
        np.random.set_state(numpy_state)
        for module, training in modules.values():
            module.training = training


def _modules(owner: Any, depth: int = 2) -> Iterator[nn.Module]:
    for value in list(getattr(owner, "__dict__", {}).values()):
        if isinstance(value, nn.Module):
            yield value
        elif depth and type(value).__module__.startswith("simulusion."):
            yield from _modules(value, depth - 1)


def _frames(model: WorldModel, frames: Any) -> torch.Tensor:
    """Clips as float (B, L, C, H, W) in [0, 1], at the model's frame size."""
    video = torch.as_tensor(frames).to(model.device)
    video = video.float() / 255.0 if video.dtype == torch.uint8 else video.float()
    size = tuple(model.spec.obs_shape[1:])
    if tuple(video.shape[-2:]) != size:
        B, L, C = video.shape[:3]
        video = nn.functional.interpolate(
            video.flatten(0, 1), size=size, mode="bilinear", align_corners=False
        ).reshape(B, L, C, *size)
    return video.clamp(0.0, 1.0)


def _actions(model: WorldModel, actions: Any, frames: torch.Tensor) -> torch.Tensor:
    """The clips' actions in the form ``model`` takes: (B, L-1) or (B, L-1, A)."""
    spec: ActionSpec = model.spec.action
    if spec.latent:
        # Genie's actions are its own: the ones it infers from the real clip.
        inferred = model.encode(frames).get("actions")
        if inferred is None or inferred.shape[1] != frames.shape[1] - 1:
            raise ValueError("The clip is longer than the model's action window.")
        return inferred
    if actions is None:
        raise ValueError("The clips have no actions to replay.")
    tensor = torch.as_tensor(actions).to(model.device)
    tensor = tensor[:, : frames.shape[1] - 1]
    batch, steps = tensor.shape[:2]
    if spec.kind == "discrete":
        if tensor.dim() == 3:  # one-hot, or a trailing axis of 1
            tensor = tensor.argmax(-1) if tensor.shape[-1] > 1 else tensor[..., 0]
        return tensor.long()
    if not torch.is_floating_point(tensor):
        tensor = nn.functional.one_hot(tensor.long().reshape(batch, steps), spec.n)
    return tensor.float().reshape(batch, steps, spec.n)


def _clipped_fraction(spec: ActionSpec, actions: torch.Tensor) -> float:
    """How many action values the model will clip to its bounds, as a fraction."""
    if spec.kind != "continuous":
        return 0.0
    outside = torch.zeros_like(actions, dtype=torch.bool)
    if spec.low is not None:
        outside |= actions < spec.low - 1e-4
    if spec.high is not None:
        outside |= actions > spec.high + 1e-4
    return float(outside.float().mean())


def _psnr(a: torch.Tensor, b: torch.Tensor) -> torch.Tensor:
    """PSNR (dB) per clip and step; identical frames give 100."""
    mse = ((a - b) ** 2).flatten(2).mean(-1)
    return (-10.0 * torch.log10(mse.clamp_min(1e-10))).cpu()


def _floats(values: torch.Tensor) -> Any:
    """Nested lists for JSON, with ``None`` where a value is not finite."""

    def clean(x: Any) -> Any:
        if isinstance(x, list):
            return [clean(v) for v in x]
        if isinstance(x, float):
            return round(x, 5) if np.isfinite(x) else None
        return x

    return clean(values.detach().cpu().tolist())


def _write_sheet(path: Path, frames: torch.Tensor) -> int:
    """Tile ``(T, C, H, W)`` into one PNG; returns its number of columns."""
    from PIL import Image

    pixels = frames.detach().nan_to_num(0.0).clamp(0, 1).mul(255).round().byte()
    video = pixels.cpu().permute(0, 2, 3, 1).numpy()
    if video.shape[-1] != 3:
        video = np.repeat(video[..., :1], 3, axis=-1)
    T, H, W, _ = video.shape
    columns = max(1, _SHEET_WIDTH // W)
    rows = -(-T // columns)
    sheet = np.zeros((rows * H, min(T, columns) * W, 3), dtype=np.uint8)
    for t, frame in enumerate(video):
        y, x = divmod(t, columns)
        sheet[y * H : (y + 1) * H, x * W : (x + 1) * W] = frame
    Image.fromarray(sheet).save(path)
    return columns


__all__ = [
    "CONTEXT_FRAMES",
    "Clips",
    "ROLLOUT_DIR",
    "ROLLOUT_NAME",
    "recent_windows",
    "record_rollout",
    "undisturbed",
    "validation_clips",
]
