"""Probes and surprise (simulusion.benchmarks.latent_physics)."""

from __future__ import annotations

from typing import Any

import numpy as np
import pytest
import torch

from simulusion.benchmarks.latent_physics import (
    embed_frames,
    fit_probe,
    latent_dataset,
    surprise_trace,
)
from simulusion.data.episode import Episode
from simulusion.world_model.protocol import ActionSpec, WorldModelSpec


def test_linear_probe_recovers_a_linear_quantity_and_not_noise():
    rng = np.random.default_rng(0)
    x = rng.normal(size=(2000, 16))
    w = rng.normal(size=(16, 2))
    y = x @ w
    good = fit_probe(x[:1500], y[:1500], x[1500:], y[1500:], kind="linear")
    assert good.r > 0.99 and good.mse < 0.02
    noise = rng.normal(size=(2000, 1))
    bad = fit_probe(x[:1500], noise[:1500], x[1500:], noise[1500:], kind="linear")
    assert abs(bad.r) < 0.15 and bad.mse > 0.8


def test_mlp_probe_fits_what_a_linear_one_cannot():
    rng = np.random.default_rng(1)
    x = rng.uniform(-2, 2, size=(4000, 2))
    y = (x**2).sum(1)
    lin = fit_probe(x[:3000], y[:3000], x[3000:], y[3000:], kind="linear")
    mlp = fit_probe(x[:3000], y[:3000], x[3000:], y[3000:], kind="mlp")
    assert mlp.mse < 0.1 < lin.mse
    with pytest.raises(ValueError, match="kind"):
        fit_probe(x, y, x, y, kind="tree")


class _Brightness:
    """A latent model whose embedding is a frame's mean brightness (x100),
    and which predicts that each action adds its sum to it."""

    def __init__(self, history: int = 2) -> None:
        self.spec = WorldModelSpec(
            family="toy",
            obs_shape=(1, 4, 4),
            action=ActionSpec("continuous", 2),
            context_frames=1,
            max_context=history,
            has_reward=False,
            has_termination=False,
            stochastic=False,
        )
        self.contexts: list[tuple[int, int]] = []

    def encode(self, frames: Any, actions: Any = None) -> dict:
        f = torch.as_tensor(np.asarray(frames), dtype=torch.float32)
        emb = f.flatten(2).mean(-1, keepdim=True) * 100  # (B, T, 1)
        n = 0 if actions is None else np.asarray(actions).shape[1]
        self.contexts.append((emb.shape[1], n))
        return {"emb": emb}

    def embedding(self, state: dict) -> torch.Tensor:
        return state["emb"][:, -1]

    def step(self, state: dict, action: Any) -> Any:
        a = torch.as_tensor(np.asarray(action), dtype=torch.float32).sum(
            -1, keepdim=True
        )
        nxt = state["emb"][:, -1:] + 100 * a.unsqueeze(1)
        return type("T", (), {"state": {"emb": nxt}})()


def test_surprise_is_flat_on_lawful_motion_and_spikes_at_a_teleport():
    # Brightness rises by the actions' sum each step; at step 12 it jumps.
    T, k = 20, 2
    actions = np.full((T - 1, 1), 0.005, np.float32)
    level = np.concatenate([[0.0], np.cumsum(actions[:, 0])])
    level[12:] += 0.3
    frames = np.ones((T, 1, 4, 4), np.float32) * level[:, None, None, None]
    model = _Brightness(history=2)
    trace = surprise_trace(model, frames, actions, frameskip=k)
    assert trace.shape == (T,)
    # Context of 2 frames k apart, then one step of k: first defined at 2k.
    assert np.isnan(trace[: 2 * k]).all() and not np.isnan(trace[2 * k : -1]).any()
    lawful = [
        t for t in range(2 * k, T) if not np.isnan(trace[t]) and not 12 <= t < 12 + k
    ]
    assert max(trace[t] for t in lawful) < 1e-6
    assert trace[12] > 100 and trace[13] > 100
    # Each prediction saw 2 context frames and the 1 action block between them.
    assert (2, 1) in model.contexts


def test_latent_dataset_embeds_frames_and_reads_state_targets():
    model = _Brightness(history=1)
    eps = [
        Episode(
            frames=np.full((6, 1, 4, 4), 10 * i, np.uint8),
            actions=np.zeros((5, 2), np.float32),
            observations={"state": np.arange(18, dtype=np.float32).reshape(6, 3) + i},
        )
        for i in range(2)
    ]
    x, ys = latent_dataset(model, eps, {"xy": slice(0, 2), "angle": 2}, every=2)
    assert (
        x.shape == (6, 1) and ys["xy"].shape == (6, 2) and ys["angle"].shape == (6, 1)
    )
    # uint8 frames are scaled by the toy encoder as given (x100).
    assert np.allclose(x[:3, 0], 0) and np.allclose(x[3:, 0], 1000)
    assert np.allclose(ys["angle"][:3, 0], [2, 8, 14])
    assert embed_frames(model, eps[0].frames).shape == (6, 1)
    with pytest.raises(KeyError, match="pose"):
        latent_dataset(model, eps, {"a": 0}, state_key="pose")


def test_pusht_block_color_can_change_mid_episode():
    pytest.importorskip("pymunk")
    from simulusion.envs.pusht import PushTEnv

    env = PushTEnv(size=64, seed=0)
    env.reset(seed=0)
    stay = env.get_state()[:2]
    before = env.step(stay)[0]["image"]
    env.block_color = (255, 0, 0)  # shows from the next observation on
    after = env.step(stay)[0]["image"]
    assert not np.array_equal(before, after)
    px = after.reshape(3, -1).T.astype(int)
    red = (px[:, 0] > 200) & (px[:, 1] < 80) & (px[:, 2] < 80)
    assert red.sum() > 20
