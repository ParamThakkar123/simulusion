"""LeRobot datasets from the Hugging Face Hub, and episodes exported as one.

The Hub is a folder here (nothing is downloaded): a stand-in copies the files
it is asked for into a cache folder, as ``huggingface_hub`` does.
"""

from __future__ import annotations

import json
import shutil
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from click.testing import CliRunner

from simulusion import cli
from simulusion.data import Episode, EpisodeFolder, EpisodeWriter
from tests.datasets.test_episodes import _make_v21, arrow  # noqa: F401

REPO = "someone/pusht"
COMMIT = "0123abcd"


@pytest.fixture
def hub(tmp_path: Path, monkeypatch: pytest.MonkeyPatch, arrow) -> Path:  # noqa: F811
    """A dataset repo ``someone/pusht``; returns the cache folder it lands in."""
    huggingface_hub = pytest.importorskip("huggingface_hub")
    remote = tmp_path / "remote"
    _make_v21(remote, [5, 4, 3], arrow)
    cache = tmp_path / "cache" / "snapshots" / COMMIT

    def snapshot_download(repo_id: str, **kwargs: Any) -> str:
        assert kwargs["repo_type"] == "dataset"
        if repo_id != REPO:
            raise huggingface_hub.errors.RepositoryNotFoundError(repo_id)
        assert kwargs["allow_patterns"] == ["meta/*"]
        shutil.copytree(remote / "meta", cache / "meta", dirs_exist_ok=True)
        return str(cache)

    def hf_hub_download(repo_id: str, filename: str, **kwargs: Any) -> str:
        assert (repo_id, kwargs["repo_type"]) == (REPO, "dataset")
        # Every file after the metadata comes from the commit that was read.
        assert kwargs["revision"] == COMMIT
        target = cache / filename
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(remote / filename, target)
        return str(target)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    monkeypatch.setattr(huggingface_hub, "hf_hub_download", hf_hub_download)
    return cache


def _files(root: Path) -> set[str]:
    return {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}


def test_a_hub_dataset_downloads_each_episode_as_it_is_read(hub: Path) -> None:
    from simulusion.data import LeRobotEpisodes

    data = LeRobotEpisodes(REPO, camera="top", revision="main")
    assert data.repo_id == REPO and data.revision == COMMIT
    assert len(data) == 3 and data.lengths == [5, 4, 3]
    assert all(name.startswith("meta/") for name in _files(hub))

    episode = data[1]
    assert episode.frames.shape == (4, 16, 16, 3)
    assert episode.actions.shape == (3, 2) and episode.language == "stack the cubes"
    fetched = {name for name in _files(hub) if not name.startswith("meta/")}
    assert fetched == {
        "data/chunk-000/episode_000001.parquet",
        "videos/chunk-000/observation.images.top/episode_000001.mp4",
    }


def test_download_fetches_the_selected_episodes(hub: Path) -> None:
    from simulusion.data import LeRobotEpisodes

    data = LeRobotEpisodes(REPO, extra_cameras="all", episodes=[0, 2])
    assert data.download() == hub
    videos = sorted(name for name in _files(hub) if name.endswith(".mp4"))
    assert len(videos) == 4 and not any("episode_000001" in name for name in videos)


def test_importing_by_repo_id_writes_an_episode_folder(
    hub: Path, tmp_path: Path
) -> None:
    result = CliRunner().invoke(
        cli.app,
        [
            "datasets",
            "import",
            "lerobot",
            REPO,
            str(tmp_path / "eps"),
            "--episodes",
            "0-1",
        ],
    )
    assert result.exit_code == 0, result.output
    folder = EpisodeFolder(tmp_path / "eps")
    assert folder.lengths == [5, 4] and folder.meta.source == f"lerobot:{REPO}"


def test_what_is_neither_a_folder_nor_a_dataset_says_so(hub: Path) -> None:
    from simulusion.data import LeRobotEpisodes

    with pytest.raises(FileNotFoundError, match="could not be downloaded"):
        LeRobotEpisodes("someone/else")
    with pytest.raises(FileNotFoundError, match="not a LeRobot dataset folder"):
        LeRobotEpisodes("no/such/local/folder")


def _episodes() -> list[Episode]:
    rng = np.random.default_rng(0)

    def episode(T: int, language: str | None) -> Episode:
        return Episode(
            frames=np.stack([np.full((16, 16, 3), 20 * t, np.uint8) for t in range(T)]),
            actions=rng.normal(size=(T - 1, 2)).astype(np.float32),
            rewards=np.arange(T - 1, dtype=np.float32),
            terminated=np.arange(T - 1) == T - 2,
            cameras={"wrist": np.full((T, 16, 16, 3), 200, np.uint8)},
            observations={"state": rng.normal(size=(T, 3)).astype(np.float32)},
            language=language,
        )

    return [episode(5, "push the block"), episode(4, None)]


def test_exported_episodes_read_back_the_same(tmp_path: Path, arrow) -> None:  # noqa: F811
    from simulusion.data import LeRobotEpisodes, export_lerobot

    _, pq = arrow
    episodes = _episodes()
    out = export_lerobot(
        episodes,
        tmp_path / "ds",
        fps=10,
        camera="top",
        task="do it",
        robot_type="so100",
    )
    info = json.loads((out / "meta" / "info.json").read_text())
    assert info["codebase_version"] == "v3.0" and info["robot_type"] == "so100"
    assert (info["total_episodes"], info["total_frames"]) == (2, 9)
    assert info["total_tasks"] == 2 and info["splits"] == {"train": "0:2"}
    assert info["features"]["action"] == {
        "dtype": "float32",
        "shape": [2],
        "names": None,
        "fps": 10.0,
    }
    assert info["features"]["next.done"]["dtype"] == "bool"
    assert info["features"]["observation.images.top"]["shape"] == [16, 16, 3]
    # Both episodes share one Parquet file and one video per camera (v3.0).
    assert {name for name in _files(out) if not name.startswith("meta/")} == {
        "data/chunk-000/file-000.parquet",
        "videos/observation.images.top/chunk-000/file-000.mp4",
        "videos/observation.images.wrist/chunk-000/file-000.mp4",
    }
    rows = pq.read_table(out / "meta/episodes/chunk-000/file-000.parquet").to_pylist()
    assert [(r["dataset_from_index"], r["dataset_to_index"]) for r in rows] == [
        (0, 5),
        (5, 9),
    ]
    assert rows[1]["videos/observation.images.top/from_timestamp"] == 0.5
    assert rows[0]["stats/action/count"] == [5]
    assert np.shape(rows[0]["stats/observation.images.top/mean"]) == (3, 1, 1)
    stats = json.loads((out / "meta" / "stats.json").read_text())
    assert stats["index"]["max"] == [8] and stats["index"]["count"] == [9]
    np.testing.assert_allclose(stats["index"]["mean"], [4.0])
    np.testing.assert_allclose(stats["index"]["std"], [np.std(np.arange(9))])
    tasks = pq.read_table(out / "meta" / "tasks.parquet").to_pylist()
    assert tasks[1] == {"task_index": 1, "__index_level_0__": "do it"}

    back = LeRobotEpisodes(out, camera="top", extra_cameras="all")
    assert back.version == "v3.0" and back.lengths == [5, 4] and back.fps == 10
    for original, read in zip(episodes, back):
        np.testing.assert_allclose(read.frames, original.frames, atol=3)
        np.testing.assert_allclose(read.cameras["wrist"], 200, atol=3)
        np.testing.assert_array_equal(read.actions, original.actions)
        np.testing.assert_array_equal(read.rewards, original.rewards)
        np.testing.assert_array_equal(read.terminated, original.terminated)
        np.testing.assert_array_equal(
            read.observations["state"], original.observations["state"]
        )
    assert [e.language for e in back] == ["push the block", "do it"]


def test_a_long_export_starts_new_files(tmp_path: Path, arrow) -> None:  # noqa: F811
    from simulusion.data import LeRobotEpisodes, export_lerobot

    episodes = _episodes() + _episodes()
    out = export_lerobot(episodes, tmp_path / "ds", fps=10, frames_per_file=9)
    assert sorted(p.name for p in (out / "data" / "chunk-000").iterdir()) == [
        "file-000.parquet",
        "file-001.parquet",
    ]
    back = LeRobotEpisodes(out)
    assert back.lengths == [5, 4, 5, 4]
    np.testing.assert_array_equal(back[2].actions, episodes[2].actions)
    np.testing.assert_allclose(back[3].frames, episodes[3].frames, atol=3)


def test_export_refuses_a_folder_in_use_and_mixed_shapes(tmp_path: Path, arrow) -> None:  # noqa: F811
    from simulusion.data import export_lerobot

    (tmp_path / "ds").mkdir()
    (tmp_path / "ds" / "notes.txt").write_text("mine")
    with pytest.raises(FileExistsError, match="not empty"):
        export_lerobot(_episodes(), tmp_path / "ds")
    wide = _episodes()[0]
    wide.observations["state"] = np.zeros((5, 7), np.float32)
    with pytest.raises(ValueError, match="one shape per feature"):
        export_lerobot([_episodes()[0], wide], tmp_path / "other")


def test_the_export_command_writes_a_dataset(tmp_path: Path, arrow) -> None:  # noqa: F811
    from simulusion.data import LeRobotEpisodes

    with EpisodeWriter(tmp_path / "eps") as writer:
        for episode in _episodes():
            writer.write(episode)
    out = tmp_path / "lerobot"
    result = CliRunner().invoke(
        cli.app,
        [
            "datasets",
            "export",
            "lerobot",
            str(tmp_path / "eps"),
            str(out),
            "--task",
            "do it",
        ],
    )
    assert result.exit_code == 0, result.output
    assert LeRobotEpisodes(out).lengths == [5, 4]
