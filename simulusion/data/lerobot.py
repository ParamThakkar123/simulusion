"""Read LeRobot datasets as Simulusion episodes.

`LeRobot`_ is the Hugging Face format most open robot datasets now ship in.
:class:`LeRobotEpisodes` reads one from a local folder or straight from the
Hugging Face Hub, without the ``lerobot`` package: the format is Parquet for
the low-dimensional signals plus MP4 per camera, described by
``meta/info.json``. Both layouts are supported:

* **v2.x**: one Parquet file and one MP4 per camera per episode, listed in
  ``meta/episodes.jsonl``.
* **v3.0**: many episodes per Parquet / MP4 file, located through the
  ``meta/episodes/`` tables (row ranges and video timestamps).

.. code-block:: python

    from simulusion.data import LeRobotEpisodes, SequenceDataset

    episodes = LeRobotEpisodes("datasets/pusht")         # a local dataset folder
    episodes = LeRobotEpisodes("lerobot/pusht")          # or a dataset on the Hub
    episodes[0].frames.shape                               # (T, 96, 96, 3)
    episodes[0].actions.shape                              # (T - 1, 2)
    windows = SequenceDataset(episodes, sequence_length=16)

or convert once to an episode folder: ``simulusion datasets import lerobot
lerobot/pusht data/pusht``. Needs ``pip install simulusion[lerobot]``
(PyArrow, PyAV and huggingface_hub). From the Hub, only the metadata is
downloaded at first; an episode's Parquet and video files are fetched when it
is read, into the ``huggingface_hub`` cache.

:func:`export_lerobot` goes the other way: it writes episodes as a LeRobot
v3.0 dataset, for LeRobot's policies and tools or for the Hub.

How LeRobot maps onto :class:`~simulusion.data.episode.Episode`: the chosen
camera becomes ``frames`` and the others ``cameras``; ``action`` becomes
``actions`` minus its last row (it leads past the final frame);
``next.reward`` and ``next.done`` become ``rewards`` and ``terminated`` the
same way, with the final ``next.done`` moved onto the last transition;
other numeric ``observation.*`` features become ``observations`` (so
``observation.state`` is ``observations["state"]``); the episode's first task
becomes ``language``.

.. _LeRobot: https://github.com/huggingface/lerobot
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional, Sequence

import numpy as np

from simulusion.data.episode import Episode
from simulusion.data.folder import DatasetMeta, EpisodeWriter
from simulusion.data.video_io import read_video

logger = logging.getLogger(__name__)

IMAGE_PREFIX = "observation.images."
_REPO_ID = re.compile(r"^[A-Za-z0-9][\w.-]*/[\w.-]+$")


class LeRobotEpisodes(Sequence[Episode]):
    """The episodes of a LeRobot dataset; ``dataset[i]`` decodes episode ``i``.

    Args:
        source: A local dataset folder, the one holding ``meta/info.json``,
            or a dataset repo id on the Hugging Face Hub (``"lerobot/pusht"``).
        camera: Feature key of the view to use as ``frames``
            (``"observation.images.top"``, or just ``"top"``). Defaults to the
            first camera in name order.
        extra_cameras: Further views to keep as ``cameras``: ``"all"``, or a
            list of keys. ``()`` keeps none (less decoding).
        episodes: Episode indices to read; all when ``None``.
        revision: For a Hub dataset, the branch, tag or commit to read.
    """

    def __init__(
        self,
        source: str | Path,
        *,
        camera: Optional[str] = None,
        extra_cameras: str | Sequence[str] = (),
        episodes: Optional[Iterable[int]] = None,
        revision: Optional[str] = None,
    ) -> None:
        _require_pyarrow()
        self.source = str(source)
        self.root = Path(source)
        #: The Hub dataset this reads, or ``None`` for a local folder.
        self.repo_id: Optional[str] = None
        self.revision = revision
        if (
            not self.root.exists()
            and isinstance(source, str)
            and _REPO_ID.match(source)
        ):
            self.repo_id = source
            self.root = _download_meta(source, revision)
            # The files of one commit, however the branch moves meanwhile.
            if self.root.parent.name == "snapshots":
                self.revision = self.root.name
        if not (self.root / "meta" / "info.json").exists():
            raise FileNotFoundError(
                f"{source} is not a LeRobot dataset folder (no meta/info.json)."
            )
        self.info: Dict[str, Any] = json.loads(
            (self.root / "meta" / "info.json").read_text(encoding="utf-8")
        )
        self.version = str(self.info.get("codebase_version", "v2.1"))
        self.fps = float(self.info.get("fps", 30))
        self.features: Dict[str, Any] = self.info.get("features", {})
        self._v3 = self.version.startswith("v3")
        self._episodes = self._read_episode_table()
        self._tasks = self._read_tasks()
        if episodes is not None:
            wanted = set(int(e) for e in episodes)
            self._episodes = [
                e for e in self._episodes if int(e["episode_index"]) in wanted
            ]
        if not self._episodes:
            raise ValueError(f"{self.source} has no episodes to read.")

        views = sorted(
            key
            for key, spec in self.features.items()
            if spec.get("dtype") in ("video", "image")
        )
        if not views:
            raise ValueError(f"{self.source} has no camera features.")
        self.camera = _match_key(camera, views) if camera else views[0]
        if extra_cameras == "all":
            extras = [v for v in views if v != self.camera]
        else:
            extras = [_match_key(c, views) for c in extra_cameras]
        self.extra_cameras = extras
        self.action_key = "action" if "action" in self.features else None
        self.observation_keys = sorted(
            key
            for key, spec in self.features.items()
            if key.startswith("observation.")
            and spec.get("dtype") not in ("video", "image", "string")
        )

    # ------------------------------------------------------------------ API

    def __len__(self) -> int:
        return len(self._episodes)

    def __getitem__(self, index: int) -> Episode:  # type: ignore[override]
        return self._read_episode(self._episodes[index])

    @property
    def lengths(self) -> List[int]:
        return [int(e["length"]) for e in self._episodes]

    @property
    def meta(self) -> DatasetMeta:
        """The episode-folder metadata this dataset converts to."""
        action = self.features.get(self.action_key or "", {})
        shape = action.get("shape") or [0]
        return DatasetMeta(
            action_kind="continuous" if self.action_key else None,
            action_dim=int(np.prod(shape)) if self.action_key else None,
            fps=self.fps,
            cameras=[_short(c) for c in self.extra_cameras],
            observation_keys=[k[len("observation.") :] for k in self.observation_keys],
            source=f"lerobot:{self.source}",
            info={
                "codebase_version": self.version,
                "robot_type": self.info.get("robot_type"),
                "camera": self.camera,
            },
        )

    def download(self) -> Path:
        """Fetch every file of the selected episodes now; returns the folder.

        Only for a Hub dataset (a local one is already there). Without it,
        files are fetched as episodes are read.
        """
        for record in self._episodes:
            self._fetch(self._data_path(record))
            for key in [self.camera, *self.extra_cameras]:
                if self.features[key].get("dtype") == "video":
                    self._fetch(self.root / self._video_path(key, record))
        return self.root

    # ------------------------------------------------------------- reading

    def _fetch(self, path: Path) -> Path:
        """``path`` under :attr:`root`, downloaded first if the Hub holds it."""
        if self.repo_id is None or path.exists():
            return path
        from huggingface_hub import hf_hub_download

        return Path(
            hf_hub_download(
                repo_id=self.repo_id,
                filename=path.relative_to(self.root).as_posix(),
                repo_type="dataset",
                revision=self.revision,
            )
        )

    def _read_episode(self, record: Dict[str, Any]) -> Episode:
        import pyarrow.compute as pc

        index = int(record["episode_index"])
        table = self._read_table(self._fetch(self._data_path(record)))
        table = table.filter(pc.equal(table["episode_index"], index))
        if "frame_index" in table.column_names:
            table = table.sort_by("frame_index")
        rows = table.num_rows
        if rows == 0:
            raise ValueError(
                f"Episode {index} has no rows in {self._data_path(record)}."
            )

        frames = self._read_view(self.camera, record, table)
        cameras = {
            _short(c): self._read_view(c, record, table) for c in self.extra_cameras
        }
        T = min([rows, len(frames), *(len(v) for v in cameras.values())])
        if T != rows or T != len(frames):
            logger.warning(
                "Episode %d: %d rows but %d decoded frames; keeping the first %d.",
                index,
                rows,
                len(frames),
                T,
            )

        def column(name: str) -> Optional[np.ndarray]:
            if name not in table.column_names:
                return None
            return _column_array(table, name)[:T]

        actions = column(self.action_key) if self.action_key else None
        rewards = column("next.reward")
        done = column("next.done")
        terminated = None
        if done is not None and T > 1:
            terminated = done[: T - 1].astype(bool).reshape(-1)
            terminated[-1] = terminated[-1] or bool(done[T - 1])
        observations = {
            key[len("observation.") :]: value
            for key in self.observation_keys
            if (value := column(key)) is not None
        }
        tasks = record.get("tasks") or []
        language = None
        if tasks:
            language = str(tasks[0])
        elif "task_index" in table.column_names and self._tasks:
            language = self._tasks.get(int(_column_array(table, "task_index")[0]))
        return Episode(
            frames=frames[:T],
            actions=None if actions is None else actions[: T - 1],
            rewards=None if rewards is None else rewards[: T - 1].reshape(-1),
            terminated=terminated,
            cameras={k: v[:T] for k, v in cameras.items()},
            observations=observations,
            language=language,
        )

    def _read_view(self, key: str, record: Dict[str, Any], table: Any) -> np.ndarray:
        if self.features[key].get("dtype") == "image":
            from io import BytesIO

            from PIL import Image

            images = []
            for cell in table.column(key).to_pylist():
                data = cell.get("bytes") if isinstance(cell, dict) else cell
                if data is None and isinstance(cell, dict) and cell.get("path"):
                    data = self._fetch(self.root / cell["path"]).read_bytes()
                if data is None:
                    raise ValueError(
                        f"An image in '{key}' has neither bytes nor a path."
                    )
                images.append(np.asarray(Image.open(BytesIO(data)).convert("RGB")))
            return np.stack(images)
        path = self._fetch(self.root / self._video_path(key, record))
        if self._v3:
            start = float(record.get(f"videos/{key}/from_timestamp", 0.0))
            end = record.get(f"videos/{key}/to_timestamp")
            if end is None:
                end = start + int(record["length"]) / self.fps
            return read_video(path, start=start, end=float(end))
        return read_video(path)

    def _data_path(self, record: Dict[str, Any]) -> Path:
        template = self.info.get("data_path")
        if self._v3:
            template = (
                template or "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
            )
            return self.root / template.format(
                chunk_index=int(record.get("data/chunk_index", 0)),
                file_index=int(record.get("data/file_index", 0)),
            )
        template = template or (
            "data/chunk-{episode_chunk:03d}/episode_{episode_index:06d}.parquet"
        )
        index = int(record["episode_index"])
        return self.root / template.format(
            episode_chunk=index // int(self.info.get("chunks_size", 1000)),
            episode_index=index,
        )

    def _video_path(self, key: str, record: Dict[str, Any]) -> str:
        template = self.info.get("video_path")
        if self._v3:
            template = template or (
                "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
            )
            return template.format(
                video_key=key,
                chunk_index=int(record.get(f"videos/{key}/chunk_index", 0)),
                file_index=int(record.get(f"videos/{key}/file_index", 0)),
            )
        template = template or (
            "videos/chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}.mp4"
        )
        index = int(record["episode_index"])
        return template.format(
            episode_chunk=index // int(self.info.get("chunks_size", 1000)),
            video_key=key,
            episode_index=index,
        )

    def _read_episode_table(self) -> List[Dict[str, Any]]:
        meta = self.root / "meta"
        if self._v3:
            import pyarrow as pa

            files = sorted((meta / "episodes").rglob("*.parquet"))
            if not files:
                raise FileNotFoundError(f"No meta/episodes/*.parquet in {self.root}.")
            table = pa.concat_tables([self._read_table(f) for f in files])
            records = table.to_pylist()
        else:
            path = meta / "episodes.jsonl"
            if not path.exists():
                raise FileNotFoundError(f"No meta/episodes.jsonl in {self.root}.")
            records = [
                json.loads(line)
                for line in path.read_text(encoding="utf-8").splitlines()
                if line.strip()
            ]
        return sorted(records, key=lambda r: int(r["episode_index"]))

    def _read_tasks(self) -> Dict[int, str]:
        meta = self.root / "meta"
        if (meta / "tasks.parquet").exists():
            table = self._read_table(meta / "tasks.parquet")
            names = table.column_names
            task_col = next(
                (c for c in ("task", "__index_level_0__") if c in names),
                None,
            )
            if task_col is None or "task_index" not in names:
                return {}
            return {
                int(i): str(t)
                for i, t in zip(
                    table["task_index"].to_pylist(), table[task_col].to_pylist()
                )
            }
        if (meta / "tasks.jsonl").exists():
            tasks = {}
            for line in (meta / "tasks.jsonl").read_text(encoding="utf-8").splitlines():
                if line.strip():
                    row = json.loads(line)
                    tasks[int(row["task_index"])] = str(row["task"])
            return tasks
        return {}

    @staticmethod
    def _read_table(path: Path) -> Any:
        import pyarrow.parquet as pq

        return pq.read_table(path)


def import_lerobot(
    source: str | Path,
    out_dir: str | Path,
    *,
    camera: Optional[str] = None,
    extra_cameras: str | Sequence[str] = (),
    episodes: Optional[Iterable[int]] = None,
    revision: Optional[str] = None,
) -> Path:
    """Convert a LeRobot dataset into an episode folder; returns ``out_dir``.

    ``source`` is a local dataset folder or a Hub dataset repo id.
    """
    dataset = LeRobotEpisodes(
        source,
        camera=camera,
        extra_cameras=extra_cameras,
        episodes=episodes,
        revision=revision,
    )
    with EpisodeWriter(out_dir, meta=dataset.meta) as writer:
        for i in range(len(dataset)):
            writer.write(dataset[i])
    return Path(out_dir)


def export_lerobot(
    episodes: Iterable[Episode],
    out_dir: str | Path,
    *,
    fps: Optional[float] = None,
    camera: str = "main",
    task: Optional[str] = None,
    robot_type: Optional[str] = None,
    frames_per_file: int = 20_000,
) -> Path:
    """Write episodes as a LeRobot v3.0 dataset; returns ``out_dir``.

    The inverse of :class:`LeRobotEpisodes`: ``frames`` become the video
    ``observation.images.<camera>`` and ``cameras`` further views;
    ``observations["state"]`` becomes ``observation.state``; ``actions``,
    ``rewards`` and ``terminated | truncated`` become ``action``,
    ``next.reward`` and ``next.done``. LeRobot stores one row per frame, so
    the last row repeats the final action, with reward 0. ``language`` (or
    ``task``, when an episode has none) is the episode's task.

    Args:
        episodes: Episodes of one environment: an
            :class:`~simulusion.data.folder.EpisodeFolder`, a list, any iterable.
        out_dir: Folder to write; it must be new or empty.
        fps: Frames per second; defaults to the episodes' own
            (``episodes.meta.fps``), else 30.
        camera: Name of the main view.
        task: Task for episodes without ``language``.
        robot_type: ``robot_type`` in ``meta/info.json``.
        frames_per_file: Start a new Parquet and video file once the current
            one holds this many frames (v3.0 keeps many episodes per file).

    Upload the folder with ``huggingface-cli upload <user>/<name> <out_dir>
    --repo-type dataset``.
    """
    _require_pyarrow()
    import pyarrow as pa
    import pyarrow.parquet as pq

    root = Path(out_dir)
    if root.exists() and any(root.iterdir()):
        raise FileExistsError(f"{root} is not empty.")
    if fps is None:
        fps = getattr(getattr(episodes, "meta", None), "fps", None) or 30.0
    fps = float(fps)
    chunk_size = 1000
    data_path = "data/chunk-{chunk_index:03d}/file-{file_index:03d}.parquet"
    video_path = "videos/{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}.mp4"
    features: Dict[str, Any] = {}
    tasks: Dict[str, int] = {}
    records: List[Dict[str, Any]] = []
    all_stats: List[Dict[str, Any]] = []
    buffered: Dict[str, List[np.ndarray]] = {}
    writers: Dict[str, _VideoWriter] = {}
    file_number = 0
    frames_in_file = 0
    total_frames = 0

    def feature(key: str, value: Dict[str, Any]) -> None:
        if features.setdefault(key, value) != value:
            raise ValueError(
                f"'{key}' differs between episodes ({features[key]} then "
                f"{value}): a LeRobot dataset has one shape per feature."
            )

    def place(number: int) -> Dict[str, int]:
        return {"chunk_index": number // chunk_size, "file_index": number % chunk_size}

    def flush() -> None:
        """Close the current Parquet and video files."""
        if not buffered:
            return
        arrays, schema = {}, {}
        for key, parts in buffered.items():
            values = np.concatenate(parts)
            dtype = features[key]["dtype"]
            if features[key]["scalar"]:
                arrays[key] = pa.array(values[:, 0])
                schema[key] = {"dtype": dtype, "_type": "Value"}
            else:
                width = values.shape[1]
                arrays[key] = pa.FixedSizeListArray.from_arrays(
                    pa.array(values.reshape(-1)), width
                )
                schema[key] = {
                    "feature": {"dtype": dtype, "_type": "Value"},
                    "length": width,
                    "_type": "Sequence",
                }
        table = pa.table(arrays).replace_schema_metadata(
            {"huggingface": json.dumps({"info": {"features": schema}})}
        )
        file = root / data_path.format(**place(file_number))
        file.parent.mkdir(parents=True, exist_ok=True)
        pq.write_table(table, file)
        buffered.clear()
        for writer in writers.values():
            writer.close()
        writers.clear()

    for index, episode in enumerate(episodes):
        T = len(episode)
        if frames_in_file and frames_in_file + T > frames_per_file:
            flush()
            file_number += 1
            frames_in_file = 0
        stats: Dict[str, Any] = {}

        def add(key: str, values: Any, *, scalar: bool = False) -> None:
            flat = np.asarray(values).reshape(T, -1)
            if flat.dtype == bool:
                dtype = "bool"
            elif np.issubdtype(flat.dtype, np.integer):
                flat, dtype = flat.astype(np.int64), "int64"
            else:
                flat, dtype = flat.astype(np.float32), "float32"
            feature(
                key,
                {
                    "dtype": dtype,
                    "shape": [flat.shape[1]],
                    "names": None,
                    "fps": fps,
                    "scalar": scalar,
                },
            )
            buffered.setdefault(key, []).append(flat)
            stats[key] = _stats(flat)

        for name, values in sorted(episode.observations.items()):
            add(f"observation.{name}", values)
        if episode.actions is not None:
            actions = np.asarray(episode.actions)
            add("action", np.concatenate([actions, actions[-1:]]) if T > 1 else actions)
        language = episode.language or task or "No task given."
        task_index = tasks.setdefault(language, len(tasks))
        add("episode_index", np.full(T, index), scalar=True)
        add("frame_index", np.arange(T), scalar=True)
        add("timestamp", np.arange(T) / fps, scalar=True)
        if episode.rewards is not None:
            add("next.reward", np.append(episode.rewards, 0.0), scalar=True)
        ends = [e for e in (episode.terminated, episode.truncated) if e is not None]
        if ends:
            done = np.logical_or.reduce(ends)
            add("next.done", np.append(done, done[-1:]), scalar=True)
        add("index", np.arange(total_frames, total_frames + T), scalar=True)
        add("task_index", np.full(T, task_index), scalar=True)

        record: Dict[str, Any] = {
            "episode_index": index,
            "data/chunk_index": place(file_number)["chunk_index"],
            "data/file_index": place(file_number)["file_index"],
            "dataset_from_index": total_frames,
            "dataset_to_index": total_frames + T,
        }
        for name, frames in {camera: episode.frames, **episode.cameras}.items():
            key = IMAGE_PREFIX + name
            if key not in writers:
                writers[key] = _VideoWriter(
                    root / video_path.format(video_key=key, **place(file_number)), fps
                )
            writer = writers[key]
            feature(
                key,
                {
                    "dtype": "video",
                    "shape": [int(frames.shape[1]), int(frames.shape[2]), 3],
                    "names": ["height", "width", "channel"],
                    "info": {
                        "video.fps": fps,
                        "video.height": int(frames.shape[1]),
                        "video.width": int(frames.shape[2]),
                        "video.channels": 3,
                        "video.codec": writer.codec,
                        "video.pix_fmt": "yuv420p",
                        "video.is_depth_map": False,
                        "has_audio": False,
                    },
                },
            )
            record[f"videos/{key}/chunk_index"] = place(file_number)["chunk_index"]
            record[f"videos/{key}/file_index"] = place(file_number)["file_index"]
            record[f"videos/{key}/from_timestamp"] = writer.frames / fps
            writer.write(frames)
            record[f"videos/{key}/to_timestamp"] = writer.frames / fps
            stats[key] = _image_stats(frames)
        record["tasks"] = [language]
        record["length"] = T
        for key, values in stats.items():
            for name, value in values.items():
                record[f"stats/{key}/{name}"] = value
        record["meta/episodes/chunk_index"] = 0
        record["meta/episodes/file_index"] = 0
        records.append(record)
        all_stats.append(stats)
        total_frames += T
        frames_in_file += T

    if not records:
        raise ValueError("There are no episodes to export.")
    flush()
    for value in features.values():
        value.pop("scalar", None)
    info = {
        "codebase_version": "v3.0",
        "robot_type": robot_type or "unknown",
        "total_episodes": len(records),
        "total_frames": total_frames,
        "total_tasks": len(tasks),
        "chunks_size": chunk_size,
        "fps": fps,
        "splits": {"train": f"0:{len(records)}"},
        "data_path": data_path,
        "video_path": video_path,
        "features": features,
    }
    meta = root / "meta"
    (meta / "episodes" / "chunk-000").mkdir(parents=True, exist_ok=True)
    (meta / "info.json").write_text(json.dumps(info, indent=4) + "\n", "utf-8")
    (meta / "stats.json").write_text(
        json.dumps(_merge_stats(all_stats), indent=4) + "\n", "utf-8"
    )
    pq.write_table(
        pa.Table.from_pylist(records),
        meta / "episodes" / "chunk-000" / "file-000.parquet",
    )
    # LeRobot keeps tasks as a pandas frame indexed by the task's text.
    pandas_meta = {
        "index_columns": ["__index_level_0__"],
        "column_indexes": [
            {
                "name": None,
                "field_name": None,
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": {"encoding": "UTF-8"},
            }
        ],
        "columns": [
            {
                "name": "task_index",
                "field_name": "task_index",
                "pandas_type": "int64",
                "numpy_type": "int64",
                "metadata": None,
            },
            {
                "name": None,
                "field_name": "__index_level_0__",
                "pandas_type": "unicode",
                "numpy_type": "object",
                "metadata": None,
            },
        ],
        "creator": {"library": "pyarrow", "version": pa.__version__},
        "pandas_version": "2.2.3",
    }
    pq.write_table(
        pa.table(
            {
                "task_index": pa.array(list(tasks.values()), type=pa.int64()),
                "__index_level_0__": pa.array(list(tasks), type=pa.string()),
            }
        ).replace_schema_metadata({"pandas": json.dumps(pandas_meta)}),
        meta / "tasks.parquet",
    )
    return root


class _VideoWriter:
    """An MP4 that episodes are appended to, one after the other."""

    def __init__(self, path: Path, fps: float) -> None:
        import av

        path.parent.mkdir(parents=True, exist_ok=True)
        self._av = av
        self._container: Any = av.open(str(path), mode="w")
        self._library = "libx264" if "libx264" in av.codecs_available else "mpeg4"
        self.codec = "h264" if self._library == "libx264" else "mpeg4"
        self._fps = fps
        self._stream: Any = None
        self.frames = 0

    def write(self, frames: np.ndarray) -> None:
        from fractions import Fraction

        frames = np.asarray(frames, dtype=np.uint8)
        if self._stream is None:
            self._stream = self._container.add_stream(
                self._library, rate=Fraction(self._fps).limit_denominator(1000)
            )
            self._stream.width = int(frames.shape[2])
            self._stream.height = int(frames.shape[1])
            self._stream.pix_fmt = "yuv420p"
            if self._library == "libx264":
                self._stream.options = {"crf": "0", "preset": "ultrafast"}
        for frame in frames:
            image = self._av.VideoFrame.from_ndarray(frame, format="rgb24")
            for packet in self._stream.encode(image):
                self._container.mux(packet)
        self.frames += len(frames)

    def close(self) -> None:
        if self._stream is not None:
            for packet in self._stream.encode():
                self._container.mux(packet)
        self._container.close()


def _stats(values: np.ndarray) -> Dict[str, Any]:
    """LeRobot's per-episode statistics of a ``(T, D)`` feature."""
    numbers = values.astype(np.float64)
    return {
        "min": values.min(axis=0).tolist(),
        "max": values.max(axis=0).tolist(),
        "mean": numbers.mean(axis=0).tolist(),
        "std": numbers.std(axis=0).tolist(),
        "count": [int(values.shape[0])],
    }


def _image_stats(frames: np.ndarray, samples: int = 100) -> Dict[str, Any]:
    """Per-channel statistics of a view in ``[0, 1]``, shaped ``(3, 1, 1)``."""
    picks = np.unique(np.linspace(0, len(frames) - 1, min(samples, len(frames))))
    pixels = frames[picks.astype(int)].reshape(-1, frames.shape[-1]) / 255.0

    def channels(values: np.ndarray) -> List[List[List[float]]]:
        return [[[float(v)]] for v in values]

    return {
        "min": channels(pixels.min(axis=0)),
        "max": channels(pixels.max(axis=0)),
        "mean": channels(pixels.mean(axis=0)),
        "std": channels(pixels.std(axis=0)),
        "count": [int(len(picks))],
    }


def _merge_stats(episodes: List[Dict[str, Any]]) -> Dict[str, Any]:
    """The dataset's statistics (``meta/stats.json``) from each episode's."""
    merged: Dict[str, Any] = {}
    for key in episodes[0]:
        parts = [e[key] for e in episodes if key in e]
        counts = np.array([p["count"][0] for p in parts], dtype=np.float64)
        means = np.array([p["mean"] for p in parts], dtype=np.float64)
        stds = np.array([p["std"] for p in parts], dtype=np.float64)
        weights = (counts / counts.sum()).reshape((-1,) + (1,) * (means.ndim - 1))
        mean = (weights * means).sum(axis=0)
        variance = (weights * (stds**2 + (means - mean) ** 2)).sum(axis=0)
        merged[key] = {
            "min": np.min([p["min"] for p in parts], axis=0).tolist(),
            "max": np.max([p["max"] for p in parts], axis=0).tolist(),
            "mean": mean.tolist(),
            "std": np.sqrt(variance).tolist(),
            "count": [int(counts.sum())],
        }
    return merged


def _download_meta(repo_id: str, revision: Optional[str]) -> Path:
    """The Hub dataset's snapshot folder, holding (so far) only ``meta/``."""
    try:
        from huggingface_hub import snapshot_download
    except ImportError as exc:
        raise ImportError(
            f"{repo_id!r} is not a local folder. To read it from the Hugging "
            "Face Hub: pip install simulusion[lerobot]"
        ) from exc
    try:
        return Path(
            snapshot_download(
                repo_id=repo_id,
                repo_type="dataset",
                revision=revision,
                allow_patterns=["meta/*"],
            )
        )
    except Exception as error:
        raise FileNotFoundError(
            f"{repo_id!r} is not a local folder, and it could not be downloaded "
            f"as a dataset from the Hugging Face Hub: {error}"
        ) from error


def _column_array(table: Any, name: str) -> np.ndarray:
    column = table.column(name)
    try:
        array = column.to_numpy()
    except Exception:
        array = np.asarray(column.to_pylist())
    if array.dtype == object:
        array = np.stack([np.asarray(v) for v in array])
    return array


def _match_key(name: str, keys: Sequence[str]) -> str:
    for candidate in (name, IMAGE_PREFIX + name):
        if candidate in keys:
            return candidate
    raise KeyError(f"No camera '{name}'; the dataset has: {', '.join(keys)}")


def _short(key: str) -> str:
    return key[len(IMAGE_PREFIX) :] if key.startswith(IMAGE_PREFIX) else key


def _require_pyarrow() -> None:
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise ImportError(
            "Reading LeRobot datasets needs PyArrow and PyAV: pip install simulusion[lerobot]"
        ) from exc


__all__ = ["LeRobotEpisodes", "export_lerobot", "import_lerobot"]
