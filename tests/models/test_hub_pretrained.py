"""from_pretrained from a directory and from the Hugging Face Hub, for the models
that gained it: LeWM, ModularRSSM and Planet; simulusion.from_pretrained; and
load_world_model with a repo id. The Hub is a folder here: nothing is downloaded.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any
from unittest.mock import Mock

import pytest
import torch

import simulusion
from simulusion.configs.lewm_config import LeWMConfig
from simulusion.models.lewm import LeWM
from simulusion.models.model_io import is_hub_repo_id, resolve_pretrained_dir
from simulusion.models.modular_rssm import (
    ConvDecoder,
    ConvEncoder,
    GRUBackbone,
    ModularRSSM,
    create_modular_rssm,
)
from simulusion.models.planet import Planet
from simulusion.world_model import as_world_model, load_world_model

REPO = "someone/a-model"
# What the stand-in Hub was asked for, in order (the hub fixture clears it).
ASKED: list[dict[str, Any]] = []


def _tiny_lewm() -> LeWM:
    return LeWM(
        LeWMConfig(
            img_size=28,
            patch_size=14,
            encoder_dim=32,
            embed_dim=32,
            encoder_depth=1,
            encoder_heads=2,
            projector_hidden_dim=16,
            action_dim=2,
            frameskip=2,
            history_size=2,
            predictor_depth=1,
            predictor_heads=2,
            predictor_dim_head=8,
            predictor_mlp_dim=32,
            sigreg_num_proj=8,
        )
    )


def _same_weights(a: torch.nn.Module, b: torch.nn.Module) -> bool:
    left, right = a.state_dict(), b.state_dict()
    return left.keys() == right.keys() and all(
        torch.equal(left[k], right[k]) for k in left
    )


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    """A folder that stands in for the repo ``someone/a-model`` on the Hub."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    repo = tmp_path / "hub" / "a-model"
    repo.mkdir(parents=True)
    ASKED.clear()

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        ASKED.append({"repo_id": repo_id, **kwargs})
        if repo_id != REPO:
            raise huggingface_hub.errors.RepositoryNotFoundError(repo_id)
        return str(repo)

    def hf_hub_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        ASKED.append({"repo_id": repo_id, "filename": filename, **kwargs})
        if repo_id != REPO or not (repo / filename).exists():
            raise FileNotFoundError(filename)
        return str(repo / filename)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    return repo


def test_lewm_round_trips_through_a_directory(tmp_path: Path) -> None:
    model = _tiny_lewm()
    file = model.save_pretrained(tmp_path / "lewm")
    assert file == tmp_path / "lewm" / "model.pt"
    assert (tmp_path / "lewm" / "config.yaml").exists()
    loaded = LeWM.from_pretrained(tmp_path / "lewm")
    assert loaded.config.encoder_dim == 32 and not loaded.training
    assert _same_weights(model, loaded)
    # The checkpoint file itself, and what WorldModel.save writes (lewm.pt).
    assert _same_weights(model, LeWM.from_pretrained(file))
    saved = as_world_model(model).save(tmp_path / "wm")
    assert _same_weights(model, LeWM.from_pretrained(saved))


def test_lewm_loads_from_the_hub(hub: Path) -> None:
    model = _tiny_lewm()
    model.save_pretrained(hub)
    loaded = simulusion.from_pretrained("lewm", REPO, revision="v1")
    assert isinstance(loaded, LeWM) and _same_weights(model, loaded)
    assert ASKED[0] == {
        "repo_id": REPO,
        "filename": "model.pt",
        "repo_type": None,
        "revision": "v1",
    }


def test_modular_rssm_round_trips_and_loads_from_the_hub(hub: Path) -> None:
    model = create_modular_rssm(
        backbone_type="lstm", action_size=3, stoch_size=8, deter_size=16, hidden_size=16
    )
    model.save_pretrained(hub)
    loaded = ModularRSSM.from_pretrained(hub)
    assert type(loaded.backbone).__name__ == "LSTMBackbone"
    assert loaded.build_config == model.build_config
    assert _same_weights(model, loaded)
    by_name = simulusion.from_pretrained("modular-rssm", REPO)
    assert _same_weights(model, by_name)


def test_a_hand_built_modular_rssm_needs_its_build_arguments(tmp_path: Path) -> None:
    model = ModularRSSM(
        ConvEncoder((3, 64, 64), 1024),
        ConvDecoder(8, 16, (3, 64, 64)),
        GRUBackbone(3, 8, 16, 16, 1024),
    )
    with pytest.raises(ValueError, match="assembled by hand"):
        model.save_pretrained(tmp_path)


def test_planet_round_trips_and_checks_the_action_size(tmp_path: Path) -> None:
    def env(action_size: int) -> Mock:
        fake = Mock()
        fake.action_size = action_size
        return fake

    cpu = torch.device("cpu")
    planet = Planet(env(2), state_size=24, latent_size=6, embedding_size=20, device=cpu)
    file = planet.save_pretrained(tmp_path / "planet")
    loaded = Planet.from_pretrained(tmp_path / "planet", env(2), device=cpu)
    assert _same_weights(planet.rssm, loaded.rssm)
    by_name = simulusion.from_pretrained("planet", file, env=env(2), device=cpu)
    assert _same_weights(planet.rssm, by_name.rssm)
    # The same file is a world model, with no environment.
    assert load_world_model(tmp_path / "planet", "planet").spec.action.n == 2
    with pytest.raises(ValueError, match="2 action dimensions"):
        Planet.from_pretrained(tmp_path / "planet", env(5), device=cpu)


def test_load_world_model_takes_a_hub_repo_id(hub: Path) -> None:
    model = _tiny_lewm()
    as_world_model(model).save(hub)
    loaded = load_world_model(REPO, device="cpu", revision="main")
    assert loaded.family == "lewm" and _same_weights(model, loaded.model)
    assert ASKED[0]["revision"] == "main"


def test_what_is_neither_a_path_nor_a_repo_says_so(hub: Path, tmp_path: Path) -> None:
    assert is_hub_repo_id("simillusion/dit-s4-cifar10")
    assert not is_hub_repo_id("runs/planet/ckpt_25.pth")
    assert not is_hub_repo_id(Path("someone/a-model"))
    assert resolve_pretrained_dir(tmp_path) == tmp_path
    with pytest.raises(FileNotFoundError, match="not a local path"):
        resolve_pretrained_dir("runs/planet/missing/model.pt")
    with pytest.raises(FileNotFoundError, match="could not be downloaded"):
        load_world_model("someone/else", "planet")
    with pytest.raises(FileNotFoundError, match="No checkpoint found"):
        LeWM.from_pretrained("someone/else")


def test_every_registered_model_has_from_pretrained() -> None:
    from simulusion.api import _PRETRAINED_CLASSES, _load_object, get_model_spec

    for name in simulusion.list_models():
        spec = get_model_spec(name)
        target = _load_object(_PRETRAINED_CLASSES.get(spec.name, spec.import_path))
        assert callable(getattr(target, "from_pretrained", None)), name
