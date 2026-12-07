"""Dataset-driven tasks that are not RL agents: dit, jepa, and World Models' V, M, C."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pytest
import torch

from simulusion.training.run import resolve_run_config, run
from simulusion.training.trainer import Trainer
from simulusion.world_model import load_world_model

from .conftest import write_episodes

# End-to-end training runs: each builds a model, trains it for a few steps,
# checkpoints, resumes and exports. On a CPU runner that takes longer than the
# suite-wide --timeout=30 allows unit tests.
pytestmark = pytest.mark.timeout(180)


def _image_folder(root: Path, n: int = 12, size: int = 32) -> Path:
    from PIL import Image

    rng = np.random.default_rng(0)
    for cls in ("a", "b"):
        (root / "train" / cls).mkdir(parents=True, exist_ok=True)
        for i in range(n // 2):
            Image.fromarray(rng.integers(0, 255, (size, size, 3), dtype=np.uint8)).save(
                root / "train" / cls / f"{i}.png"
            )
    return root


def test_dit_trains_and_exports_a_loadable_model(
    tmp_path: Path, trainer_overrides
) -> None:
    root = _image_folder(tmp_path / "imgs")
    args = [
        *trainer_overrides,
        "model.DATASET=imagefolder",
        f"model.ROOT_PATH={root.as_posix()}",
        "image_folder=train",
        "model.VAL_SPLIT=0.25",
        "model.BATCH=4",
        "model.IMG_SIZE=32",
        "model.PATCH=8",
        "model.WIDTH=32",
        "model.DEPTH=1",
        "model.HEADS=2",
        "model.TIMESTEPS=10",
        "model.NUM_WORKERS=0",
        "val_batches=1",
        "trainer.max_steps=3",
        "trainer.eval_every=3",
    ]
    result = run(overrides=args, task="dit")
    assert "val_loss" in result.metrics and result.world_model_path is None
    from simulusion.models.diffusion.DiT import DiT

    model = DiT.from_pretrained(result.model_path / "dit_model.pth").eval()
    with torch.no_grad():
        out = model(torch.randn(1, 3, 32, 32), torch.zeros(1, dtype=torch.long), None)
    assert out.shape[-2:] == (32, 32)

    resumed = run(
        overrides=[*args, "trainer.max_steps=4", "trainer.resume=auto"], task="dit"
    )
    assert resumed.iterations == 4


def test_dit_optimizer_validation(
    tmp_path: Path, trainer_overrides, monkeypatch: pytest.MonkeyPatch
) -> None:
    root = _image_folder(tmp_path / "imgs")
    base_args = [
        *trainer_overrides,
        "model.DATASET=imagefolder",
        f"model.ROOT_PATH={root.as_posix()}",
        "image_folder=train",
        "model.VAL_SPLIT=0.25",
        "model.BATCH=4",
        "model.IMG_SIZE=32",
        "model.PATCH=8",
        "model.WIDTH=32",
        "model.DEPTH=1",
        "model.HEADS=2",
        "model.TIMESTEPS=10",
        "model.NUM_WORKERS=0",
        "val_batches=1",
        "trainer.max_steps=2",
        "trainer.eval_every=2",
    ]
    with pytest.raises(ValueError, match="Unknown DiT optimizer"):
        run(overrides=[*base_args, "model.OPTIMIZER=sgd"], task="dit")

    with monkeypatch.context() as mp:
        mp.delattr(torch.optim, "Muon", raising=False)
        with pytest.raises(RuntimeError, match="torch.optim.Muon"):
            run(overrides=[*base_args, "model.OPTIMIZER=muon"], task="dit")


_NO_MUON = pytest.mark.skipif(
    not hasattr(torch.optim, "Muon"), reason="torch.optim.Muon needs PyTorch >= 2.9"
)


def _tiny_dit():
    from simulusion.models.diffusion.DiT import DiT

    return DiT(
        img_size=32,
        patch_size=8,
        in_channels=3,
        d_model=32,
        depth=1,
        heads=2,
        t_dim=256,
        num_classes=2,
    )


def test_muon_takes_only_hidden_weight_matrices() -> None:
    from simulusion.training.tasks.dit import _muon_param_split

    net = _tiny_dit()
    frozen = next(p for p in net.transformer_blocks.parameters() if p.ndim == 2)
    frozen.requires_grad = False
    muon, adamw = _muon_param_split(net)
    muon_ids, adamw_ids = {id(p) for p in muon}, {id(p) for p in adamw}

    assert muon and all(p.ndim == 2 for p in muon)
    assert not muon_ids & adamw_ids
    # The label embedding and the output head stay on AdamW.
    assert id(net.y_embedder.embedding_table.weight) in adamw_ids
    assert {id(p) for p in net.final_layer.parameters()} <= adamw_ids
    # Frozen parameters go to neither; every trainable one goes to exactly one.
    assert id(frozen) not in muon_ids | adamw_ids
    trainable = {id(p) for p in net.parameters() if p.requires_grad}
    assert muon_ids | adamw_ids == trainable


@_NO_MUON
def test_muon_pair_matches_adamw_rms_and_restores_its_state() -> None:
    from simulusion.training.tasks.dit import _MuonWithAdamW, _muon_param_split

    def make(net):
        muon, adamw = _muon_param_split(net)
        return _MuonWithAdamW(muon, adamw, lr=1e-3, weight_decay=0.0)

    torch.manual_seed(0)
    net = _tiny_dit()
    opt = make(net)
    assert opt._muon.param_groups[0]["adjust_lr_fn"] == "match_rms_adamw"
    for p in net.parameters():
        p.grad = torch.randn_like(p)
    opt.step()

    fresh = _tiny_dit()
    fresh.load_state_dict(net.state_dict())
    restored = make(fresh)
    restored.load_state_dict(opt.state_dict())
    buffers = [s["momentum_buffer"] for s in restored._muon.state.values()]
    originals = [s["momentum_buffer"] for s in opt._muon.state.values()]
    assert buffers and len(buffers) == len(originals)
    for a, b in zip(buffers, originals):
        torch.testing.assert_close(a, b)
    assert restored._adamw is not None and restored._adamw.state


@_NO_MUON
def test_dit_trains_and_resumes_with_muon(tmp_path: Path, trainer_overrides) -> None:
    root = _image_folder(tmp_path / "imgs")
    muon_args = [
        *trainer_overrides,
        "model.DATASET=imagefolder",
        f"model.ROOT_PATH={root.as_posix()}",
        "image_folder=train",
        "model.VAL_SPLIT=0.25",
        "model.BATCH=4",
        "model.IMG_SIZE=32",
        "model.PATCH=8",
        "model.WIDTH=32",
        "model.DEPTH=1",
        "model.HEADS=2",
        "model.TIMESTEPS=10",
        "model.NUM_WORKERS=0",
        "model.OPTIMIZER=muon",
        "val_batches=1",
        "trainer.max_steps=2",
        "trainer.eval_every=2",
    ]
    result = run(overrides=muon_args, task="dit")
    assert result.iterations == 2
    resumed = run(
        overrides=[*muon_args, "trainer.max_steps=3", "trainer.resume=auto"],
        task="dit",
    )
    assert resumed.iterations == 3


def test_jepa_trains_with_ema_target_and_resumes(
    tmp_path: Path, trainer_overrides
) -> None:
    root = _image_folder(tmp_path / "imgs", n=16)
    args = [
        *trainer_overrides,
        "model.dataset=imagefolder",
        f"model.root_path={root.as_posix()}",
        "model.image_folder=train",
        "model.model_name=vit_tiny",
        "model.crop_size=64",
        "model.patch_size=8",
        "model.pred_depth=1",
        "model.pred_emb_dim=48",
        "model.batch_size=4",
        "model.num_workers=0",
        "model.pin_mem=false",
        "model.min_keep=2",
        "model.epochs=2",
        "model.warmup=1",
        "trainer.max_steps=3",
    ]
    first = run(overrides=args, task="jepa")
    assert first.progress == 3
    state = torch.load(first.model_path / "ijepa.pth.tar", weights_only=True)
    assert {"encoder", "predictor", "target_encoder"} <= set(state)
    # The target encoder trails the online one (EMA), so they differ.
    key = next(k for k in state["encoder"] if k.endswith("weight"))
    assert not torch.equal(state["encoder"][key], state["target_encoder"][key])

    resumed = run(
        overrides=[*args, "trainer.max_steps=5", "trainer.resume=auto"], task="jepa"
    )
    assert resumed.iterations == 5


class _FrameEnv:
    """Only reset() is used in dream mode; step() is for env mode."""

    def __init__(self) -> None:
        self.t = 0

    def reset(self, *args, **kwargs):
        self.t = 0
        return {"image": np.full((3, 64, 64), 100, np.uint8)}, {}

    def step(self, action):
        self.t += 1
        return (
            {"image": np.full((3, 64, 64), 100, np.uint8)},
            float(np.sum(action)),
            self.t >= 5,
            False,
            {},
        )


@pytest.mark.parametrize("mode", ["dream", "env"])
def test_world_models_vae_then_mdrnn_then_controller(
    tmp_path: Path, trainer_overrides, mode
) -> None:
    data = write_episodes(
        tmp_path / "eps", count=4, length=10, size=64, actions=("continuous", 3)
    )
    base = [o.replace("run_name=run", "run_name=") for o in trainer_overrides]

    vae = run(
        overrides=[
            *base[:2],
            *base[3:],
            "trainer.run_name=vae",
            "model.latent_size=8",
            f"data.path={data.as_posix()}",
            "data.batch_size=4",
            "data.val_fraction=0.25",
            "trainer.max_steps=2",
            "trainer.eval_every=2",
        ],
        task="vae",
    )
    assert "val_loss" in vae.metrics and (vae.model_path / "vae.tar").exists()

    mdrnn = run(
        overrides=[
            *base[:2],
            *base[3:],
            "trainer.run_name=mdrnn",
            f"vae={(vae.model_path / 'vae.tar').as_posix()}",
            "model.seq_len=4",
            "model.hidden_size=16",
            "model.gmm_components=2",
            f"data.path={data.as_posix()}",
            "data.batch_size=2",
            "trainer.max_steps=2",
        ],
        task="mdrnn",
    )
    model = load_world_model(mdrnn.world_model_path, device="cpu")
    assert model.spec.family == "world-models" and model.spec.action.n == 3
    state = model.encode(torch.rand(1, 2, 3, 64, 64), torch.zeros(1, 1, 3))
    out = model.rollout(state, torch.zeros(1, 2, 3))
    assert out.frames.shape == (1, 2, 3, 64, 64) and out.rewards.shape == (1, 2)

    # Only the controller needs the `worldmodels` extra; V and M are checked above.
    pytest.importorskip("cma")
    cls, tcfg, cfg, resolved = resolve_run_config(
        overrides=[
            *base[:2],
            *base[3:],
            f"trainer.run_name=ctrl_{mode}",
            f"world_model={mdrnn.world_model_path.as_posix()}",
            f"mode={mode}",
            "model.pop_size=4",
            "model.n_samples=1",
            "model.time_limit=5",
            "trainer.max_steps=2",
            "trainer.eval_every=2",
        ],
        task="controller",
    )
    result = Trainer(tcfg, run_config=resolved).fit(cls(cfg, env_factory=_FrameEnv))
    assert result.progress == 2 and "eval_return" in result.metrics
    saved = torch.load(result.model_path / "controller.tar", weights_only=True)
    assert saved["state_dict"]["fc.weight"].shape == (3, 8 + 16)
