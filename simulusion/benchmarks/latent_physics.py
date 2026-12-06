"""How much physics a latent world model has learned: probes and surprise.

Two measures from the latent world-model literature, as used by LeWorldModel
(Maes et al., 2026, Sec. 5) for any model that exposes embeddings:

* **Probing** (Tab. 1, 3, 4): fit a linear and a small MLP regressor from a
  frame's embedding to a physical quantity (agent position, block pose, ...)
  on some episodes, and report the held-out mean squared error and Pearson
  correlation. :func:`latent_dataset` embeds the frames of an episode folder
  and reads targets from its ``obs.state``; :func:`fit_probe` fits one probe.
* **Violation of expectation** (Fig. 10): along a trajectory, the surprise at
  a frame is the squared error between the embedding the model predicted for
  it from the frames before (and the actions between them) and the embedding
  of the frame itself. A physically impossible event, such as an object
  teleporting, should make it spike. :func:`surprise_trace` computes it.

Both work with any :class:`~simulusion.world_model.WorldModel` that has an
``embedding(state)`` method (LeWM's ``(B, D)`` latent).

Targets are z-scored with the training split's statistics, so the MSE is in
units of the target's standard deviation and comparable across quantities.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Mapping, Optional, Sequence

import numpy as np
import torch
from torch import nn


@dataclass(frozen=True)
class ProbeResult:
    """A probe's held-out fit.

    Attributes:
        mse: Mean squared error over test samples, in z-scored target units.
        mse_std: Standard deviation of the per-sample squared error.
        r: Pearson correlation of prediction and target, averaged over the
            target's dimensions.
    """

    mse: float
    mse_std: float
    r: float

    def to_json(self) -> dict[str, float]:
        return {"mse": self.mse, "mse_std": self.mse_std, "r": self.r}


def fit_probe(
    train_x: Any,
    train_y: Any,
    test_x: Any,
    test_y: Any,
    *,
    kind: str = "linear",
    hidden: int = 256,
    steps: int = 3000,
    batch_size: int = 1024,
    lr: float = 1e-3,
    weight_decay: float = 0.0,
    seed: int = 0,
    device: Optional[str | torch.device] = None,
) -> ProbeResult:
    """Fit a ``"linear"`` or ``"mlp"`` probe from embeddings to targets.

    Embeddings and targets are z-scored with the training split's mean and
    standard deviation; the probe is trained with Adam on minibatch MSE and
    scored on the test split.

    Args:
        train_x, test_x: Embeddings ``(N, D)``.
        train_y, test_y: Targets ``(N,)`` or ``(N, K)``.
        kind: ``"linear"`` (one linear layer) or ``"mlp"`` (one hidden ReLU
            layer of ``hidden`` units).
        steps: Optimizer steps.
    """
    if kind not in ("linear", "mlp"):
        raise ValueError("kind must be 'linear' or 'mlp'.")
    dev = torch.device(device) if device is not None else torch.device("cpu")
    gen = torch.Generator().manual_seed(seed)
    torch.manual_seed(seed)

    def tensor(a: Any) -> torch.Tensor:
        t = torch.as_tensor(np.asarray(a), dtype=torch.float32)
        return t.reshape(t.shape[0], -1)

    xtr, ytr, xte, yte = (tensor(a) for a in (train_x, train_y, test_x, test_y))
    xm, xs = xtr.mean(0), xtr.std(0).clamp_min(1e-6)
    ym, ys = ytr.mean(0), ytr.std(0).clamp_min(1e-6)
    xtr, xte = (xtr - xm) / xs, (xte - xm) / xs
    ytr, yte = (ytr - ym) / ys, (yte - ym) / ys
    D, K = xtr.shape[1], ytr.shape[1]
    probe: nn.Module = (
        nn.Linear(D, K)
        if kind == "linear"
        else nn.Sequential(nn.Linear(D, hidden), nn.ReLU(), nn.Linear(hidden, K))
    )
    probe = probe.to(dev)
    opt = torch.optim.Adam(probe.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)
    xtr, ytr = xtr.to(dev), ytr.to(dev)
    n = xtr.shape[0]
    for _ in range(int(steps)):
        idx = torch.randint(0, n, (min(batch_size, n),), generator=gen).to(dev)
        loss = (probe(xtr[idx]) - ytr[idx]).pow(2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        pred = probe(xte.to(dev)).cpu()
    err = (pred - yte).pow(2).mean(1)
    rs = []
    for k in range(K):
        p, t = pred[:, k] - pred[:, k].mean(), yte[:, k] - yte[:, k].mean()
        denom = float(p.norm() * t.norm())
        rs.append(float((p * t).sum()) / denom if denom > 0 else 0.0)
    return ProbeResult(float(err.mean()), float(err.std()), float(np.mean(rs)))


def embed_frames(world_model: Any, frames: Any, *, batch_size: int = 64) -> np.ndarray:
    """Embeddings ``(N, D)`` of ``N`` independent frames (channel-first or -last)."""
    frames = np.asarray(frames)
    out = []
    for i in range(0, len(frames), batch_size):
        chunk = frames[i : i + batch_size][:, None]  # (B, 1, ...): B one-frame contexts
        state = world_model.encode(chunk)
        out.append(world_model.embedding(state).float().cpu().numpy())
    return np.concatenate(out) if out else np.zeros((0, 0), np.float32)


def latent_dataset(
    world_model: Any,
    episodes: Sequence[Any],
    targets: Mapping[str, Any],
    *,
    every: int = 1,
    state_key: str = "state",
    batch_size: int = 64,
) -> tuple[np.ndarray, dict[str, np.ndarray]]:
    """Embed the frames of ``episodes`` and gather the probe targets.

    Args:
        episodes: Episodes with ``frames`` and an ``observations[state_key]``
            array of simulator states (``obs.state`` in the episode file).
        targets: Name -> index or slice into the state vector, e.g.
            ``{"agent": slice(0, 2), "block": slice(2, 4), "angle": 4}``.
        every: Keep every ``every``-th frame.

    Returns:
        ``(embeddings (N, D), {name: (N, K)})``.
    """
    embs: list[np.ndarray] = []
    ys: dict[str, list[np.ndarray]] = {name: [] for name in targets}
    for episode in episodes:
        states = _states(episode, state_key)
        frames = np.asarray(episode.frames)[::every]
        states = states[::every][: len(frames)]
        embs.append(embed_frames(world_model, frames, batch_size=batch_size))
        for name, index in targets.items():
            ys[name].append(np.asarray(states[:, index]).reshape(len(states), -1))
    return np.concatenate(embs), {k: np.concatenate(v) for k, v in ys.items()}


def _states(episode: Any, key: str) -> np.ndarray:
    values = getattr(episode, "observations", None) or {}
    if key not in values:
        raise KeyError(f"Episode has no observation '{key}'.")
    return np.asarray(values[key])


@torch.no_grad()
def surprise_trace(
    world_model: Any,
    frames: Any,
    actions: Any,
    *,
    frameskip: int = 1,
    history: Optional[int] = None,
) -> np.ndarray:
    """Per-frame surprise along one trajectory (violation of expectation).

    For every frame ``t + frameskip`` that has ``history`` frames before it,
    ``frameskip`` apart, the model encodes those context frames with the
    action blocks between them, predicts one step with the block taken from
    ``t``, and the surprise is the mean squared error between that predicted
    embedding and the frame's own. Frames without enough context are NaN.

    Args:
        frames: ``(T, ...)`` raw frames, one per environment step.
        actions: ``(T - 1, a)`` environment actions; ``frameskip`` of them
            make one model action block.
        history: Context frames; the model's longest context by default.

    Returns:
        ``(T,)`` surprise, NaN where it is undefined.
    """
    frames = np.asarray(frames)
    actions = np.asarray(actions, np.float32).reshape(len(frames) - 1, -1)
    k = int(frameskip)
    K = int(history or getattr(world_model.spec, "max_context", 1) or 1)
    T = len(frames)
    first = (K - 1) * k
    starts = list(range(first, T - k))
    out = np.full(T, np.nan, np.float32)
    if not starts:
        return out

    def block(j: int) -> np.ndarray:
        return actions[j : j + k].reshape(-1)

    ctx = np.stack([frames[t - first : t + 1 : k] for t in starts])
    blocks = (
        np.stack([np.stack([block(j) for j in range(t - first, t, k)]) for t in starts])
        if K > 1
        else None
    )
    nxt = np.stack([block(t) for t in starts])
    target = np.stack([frames[t + k] for t in starts])
    batch = 64
    for i in range(0, len(starts), batch):
        sl = slice(i, i + batch)
        state = world_model.encode(ctx[sl], None if blocks is None else blocks[sl])
        pred = world_model.embedding(world_model.step(state, nxt[sl]).state)
        seen = world_model.embedding(world_model.encode(target[sl][:, None]))
        err = (pred - seen).pow(2).mean(-1).float().cpu().numpy()
        for j, t in enumerate(starts[sl]):
            out[t + k] = err[j]
    return out


__all__ = [
    "ProbeResult",
    "embed_frames",
    "fit_probe",
    "latent_dataset",
    "surprise_trace",
]
