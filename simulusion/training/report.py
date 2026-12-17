"""Report a run to a Simulusion Platform, where its dashboard is.

A run directory holds everything the platform's dashboard shows: the config,
``metrics.jsonl``, ``status.json``, the end of ``train.log``, the checkpoints
and the imagined rollouts. :class:`PlatformReport` sends what is new in it to
the platform every few seconds, from a thread of its own, so training never
waits on the network::

    export PLATFORM_URL=https://platform.example.com
    export PLATFORM_TOKEN=spt_...        # a member's API token
    simulusion train --config dreamer-wm   # reported as it trains

The platform's experiments get both variables, so the runs they start are
reported without anything set. A run trained offline is sent afterwards with
``simulusion sync runs/<name>``.

Each run directory keeps its key on the platform in ``.platform.json``: a
resumed run, and a run synced again, report to the same run there. The
platform skips metrics lines it already has, so nothing is counted twice.
A report that fails is retried later; training goes on regardless.
"""

from __future__ import annotations

import json
import logging
import math
import os
import socket
import threading
import urllib.error
import urllib.parse
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Mapping, Optional

logger = logging.getLogger("simulusion.report")

URL_ENV = "PLATFORM_URL"
TOKEN_ENV = "PLATFORM_TOKEN"
STATE_NAME = ".platform.json"
#: Seconds between reports while training.
EVERY_S = 5.0
#: Seconds a report waits for the platform.
TIMEOUT_S = 30.0
#: Metrics lines sent in one request.
BATCH = 2000
#: The end of train.log sent.
LOG_TAIL = 256 * 1024
#: Metrics files, preferred first (the older entrypoints write the trainer's
#: own log under the first name, beside a family's metrics.jsonl).
METRICS_NAMES = ("train_metrics.jsonl", "metrics.jsonl")
CONFIG_NAMES = ("run_config.yaml", "config.yaml")


class PlatformError(RuntimeError):
    """The platform refused a report, or could not be reached."""


def platform_from_env(
    url: Optional[str] = None, token: Optional[str] = None
) -> Optional[tuple[str, str]]:
    """``(url, token)`` from the arguments or the environment, or ``None``."""
    url = url or os.environ.get(URL_ENV, "")
    token = token or os.environ.get(TOKEN_ENV, "")
    if not url.strip() or not token.strip():
        return None
    return url.strip().rstrip("/"), token.strip()


class PlatformReport:
    """Sends a run directory's files to the platform as they change.

    Args:
        run_dir: The run directory.
        url: The platform's address.
        token: An API token of a member of the team the run belongs to.
        metrics_name: The metrics file's name; found when ``None``.
        config_name: The config file's name; found when ``None``.
        name: The run's name on the platform (default: the directory's).
    """

    def __init__(
        self,
        run_dir: str | Path,
        url: str,
        token: str,
        *,
        metrics_name: Optional[str] = None,
        config_name: Optional[str] = None,
        name: Optional[str] = None,
    ) -> None:
        self.run_dir = Path(run_dir)
        self.url = url.rstrip("/")
        self.token = token
        self.metrics_name = metrics_name
        self.config_name = config_name
        self.name = name or self.run_dir.name
        self.run_id: Optional[str] = None
        self.page: Optional[str] = None
        self._key = self._load_key()
        self._lines = 0  # metrics lines the platform has
        self._offset = 0  # where the next of them starts in the file
        self._sent: dict[str, Any] = {}  # what was sent, to send only changes
        self._rollouts: set[str] = set()
        self._thread: Optional[threading.Thread] = None
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._failing = False

    # ------------------------------------------------------------ running

    def start(self, every: float = EVERY_S) -> None:
        """Report every ``every`` seconds from a thread, until :meth:`close`."""
        if self._thread is not None:
            return

        def loop() -> None:
            while not self._stop.wait(every):
                self._quietly()

        self._quietly()
        self._thread = threading.Thread(
            target=loop, name="simulusion-report", daemon=True
        )
        self._thread.start()

    def close(self, timeout: float = TIMEOUT_S) -> None:
        """Stop the thread and send what is left (the final state, last lines)."""
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout)
            self._thread = None
        self._quietly()

    def _quietly(self) -> None:
        try:
            self.sync()
        except Exception as exc:  # a report must never end a training run
            if not self._failing:
                logger.warning(
                    "Could not report this run to %s (%s); retrying as it trains.",
                    self.url,
                    exc,
                )
            self._failing = True
        else:
            if self._failing:
                logger.info("Reporting to %s again.", self.url)
            self._failing = False

    def sync(self) -> None:
        """Send everything new; raises :class:`PlatformError` if it cannot."""
        with self._lock:
            self._open()
            self._send_metrics()
            self._send_rollouts()
            self._send_log()
            self._send_status()  # last: "finished" only once the rest is in

    # -------------------------------------------------------------- parts

    def _open(self) -> None:
        config_path = self._find(self.config_name, CONFIG_NAMES)
        config = _read_text(config_path) if config_path else None
        info = _read_json(self.run_dir / "run.json")
        body: dict[str, Any] = {
            "name": self.name,
            "task": info.get("task"),
            "unit": info.get("progress_unit"),
            "host": socket.gethostname(),
            "info": info or None,
        }
        if config is not None:
            body["config"] = config
            body["config_flat"] = _flatten_yaml(config)
        if self.run_id is not None and self._sent.get("open") == body:
            return
        reply = self._request(
            "PUT", f"/v0/training-runs/by-key/{self._key}", json_body=body
        )
        if self.run_id is None:
            self.run_id = str(reply["id"])
            self.page = self.url + str(reply.get("url") or "")
            logger.info("Reporting this run to %s", self.page)
            self._seek(int(reply.get("lines") or 0))
        self._sent["open"] = body

    def _send_metrics(self) -> None:
        path = self._find(self.metrics_name, METRICS_NAMES)
        if path is None:
            return
        try:
            size = path.stat().st_size
        except OSError:
            return
        if size < self._offset:  # the file was started over
            self._seek(0)
        while True:
            lines, ends = _complete_lines(path, self._offset, BATCH)
            if not lines:
                return
            reply = self._request(
                "POST",
                f"/v0/training-runs/{self.run_id}/metrics",
                json_body={"start": self._lines, "lines": lines},
            )
            have = int(reply["next"])
            if have == self._lines + len(lines):
                self._lines, self._offset = have, ends[-1]
            else:  # the platform has more or fewer lines than thought
                self._seek(have)
                if self._lines != have:
                    return  # the file has fewer: wait for it to grow

    def _seek(self, lines: int) -> None:
        """Make line ``lines`` of the metrics file the next one to send."""
        self._lines, self._offset = 0, 0
        path = self._find(self.metrics_name, METRICS_NAMES)
        if path is None or lines <= 0:
            return
        while self._lines < lines:
            batch, ends = _complete_lines(
                path, self._offset, min(BATCH, lines - self._lines)
            )
            if not batch:
                return
            self._lines += len(batch)
            self._offset = ends[-1]

    def _send_rollouts(self) -> None:
        root = self.run_dir / "rollouts"
        try:
            folders = sorted(
                (
                    d
                    for d in root.iterdir()
                    if d.is_dir() and d.name.startswith("step_")
                ),
                key=lambda d: d.name,
            )
        except OSError:
            return
        for folder in folders:
            if folder.name in self._rollouts:
                continue
            record = _read_json(folder / "rollout.json")
            if not record.get("clips"):
                continue  # still being written (it is renamed into place)
            step = int(folder.name[len("step_") :])
            for clip in record["clips"]:
                for side in ("real", "model"):
                    data = (folder / clip[side]).read_bytes()
                    self._request(
                        "PUT",
                        f"/v0/training-runs/{self.run_id}/rollouts/{step}/sheets/"
                        + urllib.parse.quote(clip[side]),
                        data=data,
                        content_type="image/png",
                    )
            self._request(
                "PUT",
                f"/v0/training-runs/{self.run_id}/rollouts/{step}",
                json_body=record,
            )
            self._rollouts.add(folder.name)

    def _send_log(self) -> None:
        path = self.run_dir / "train.log"
        try:
            size = path.stat().st_size
        except OSError:
            return
        if self._sent.get("log") == size:
            return
        with path.open("rb") as file:
            start = max(0, size - LOG_TAIL)
            file.seek(start)
            data = file.read(size - start)
        if start:
            data = data[data.find(b"\n") + 1 :]  # from a line's start
        self._request(
            "PUT",
            f"/v0/training-runs/{self.run_id}/log",
            json_body={"text": data.decode("utf-8", "replace"), "size": size},
        )
        self._sent["log"] = size

    def _send_status(self) -> None:
        status = _read_json(self.run_dir / "status.json")
        if not status:
            return
        checkpoints = _checkpoints(self.run_dir / "checkpoints")
        body = {"status": status, "checkpoints": checkpoints}
        if self._sent.get("status") == body:
            return
        self._request("PUT", f"/v0/training-runs/{self.run_id}/status", json_body=body)
        self._sent["status"] = body

    # ------------------------------------------------------------ helpers

    def _find(self, name: Optional[str], names: tuple[str, ...]) -> Optional[Path]:
        for candidate in (name,) if name else names:
            path = self.run_dir / candidate
            if path.is_file():
                return path
        return None

    def _load_key(self) -> str:
        """The run's key on the platform, made the first time and kept."""
        path = self.run_dir / STATE_NAME
        state = _read_json(path)
        key = state.get("key")
        if isinstance(key, str) and key:
            return key
        key = uuid.uuid4().hex
        try:
            self.run_dir.mkdir(parents=True, exist_ok=True)
            path.write_text(json.dumps({"key": key}) + "\n", encoding="utf-8")
        except OSError:
            pass  # reported all the same; a resume reports as a new run
        return key

    def _request(
        self,
        method: str,
        path: str,
        *,
        json_body: Any = None,
        data: Optional[bytes] = None,
        content_type: str = "application/json",
    ) -> Any:
        if json_body is not None:
            data = json.dumps(_finite(json_body), allow_nan=False, default=str).encode()
        request = urllib.request.Request(
            self.url + path,
            data=data,
            method=method,
            headers={
                "Authorization": f"Bearer {self.token}",
                "Content-Type": content_type,
                "User-Agent": "simulusion-report",
            },
        )
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_S) as reply:
                text = reply.read()
        except urllib.error.HTTPError as exc:
            raise PlatformError(f"{method} {path}: {exc.code} {_detail(exc)}") from None
        except (OSError, ValueError) as exc:
            raise PlatformError(f"{type(exc).__name__}: {exc}") from None
        return json.loads(text) if text else None


def sync_run(
    run_dir: str | Path, url: Optional[str] = None, token: Optional[str] = None
) -> PlatformReport:
    """Send a run directory to the platform once; returns the report (its
    ``page`` is the run's page there).

    Raises:
        PlatformError: The platform is not set, refused or could not be reached.
    """
    platform = platform_from_env(url, token)
    if platform is None:
        raise PlatformError(
            f"Set {URL_ENV} and {TOKEN_ENV} (or pass --url and --token) to "
            "say where to send the run."
        )
    report = PlatformReport(run_dir, *platform)
    report.sync()
    return report


def _complete_lines(path: Path, offset: int, limit: int) -> tuple[list[str], list[int]]:
    """Up to ``limit`` whole lines from ``offset``, and where each ends. A
    half-written last line waits for the next report; blank lines are skipped
    but still advance the offset (they are not counted as lines)."""
    lines: list[str] = []
    ends: list[int] = []
    try:
        with path.open("rb") as file:
            file.seek(offset)
            position = offset
            while len(lines) < limit:
                raw = file.readline()
                if not raw.endswith(b"\n"):
                    break
                position += len(raw)
                text = raw.decode("utf-8", "replace").strip()
                if text:
                    lines.append(text)
                    ends.append(position)
                elif ends:
                    ends[-1] = position
    except OSError:
        pass
    return lines, ends


def _checkpoints(root: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    try:
        folders = [p for p in root.iterdir() if p.is_dir()]
    except OSError:
        return out
    for folder in folders:
        meta = _read_json(folder / "checkpoint.json")
        if not meta:
            continue  # still being written
        out.append(
            {
                "name": folder.name,
                "path": str(folder.resolve()),
                "progress": meta.get("progress"),
                "time": meta.get("time"),
                "bytes": _tree_size(folder),
            }
        )
    return sorted(out, key=lambda c: (c["progress"] or 0, c["name"]))


def _tree_size(folder: Path) -> int:
    total = 0
    for base, _, files in os.walk(folder):
        for name in files:
            try:
                total += os.path.getsize(os.path.join(base, name))
            except OSError:
                continue
    return total


def _flatten_yaml(text: str) -> Optional[dict[str, str]]:
    import yaml

    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        return None
    return _flatten(parsed) if isinstance(parsed, dict) else None


def _flatten(config: Mapping[str, Any], prefix: str = "") -> dict[str, str]:
    flat: dict[str, str] = {}
    for key, value in config.items():
        name = f"{prefix}{key}"
        if isinstance(value, Mapping) and value:
            flat.update(_flatten(value, f"{name}."))
        else:
            flat[name] = json.dumps(value, default=str)
    return flat


def _read_text(path: Path) -> Optional[str]:
    try:
        return path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return None


def _read_json(path: Path) -> dict[str, Any]:
    """The file's JSON object; empty when missing or being replaced."""
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return loaded if isinstance(loaded, dict) else {}


def _finite(value: Any) -> Any:
    """``value`` with NaN and infinities as ``None``: JSON has neither."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, Mapping):
        return {str(k): _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def _detail(exc: urllib.error.HTTPError) -> str:
    try:
        body = json.loads(exc.read() or b"{}")
    except ValueError:
        return exc.reason or ""
    detail = body.get("detail") if isinstance(body, dict) else None
    return str(detail or exc.reason or "")


__all__ = [
    "PlatformError",
    "PlatformReport",
    "platform_from_env",
    "sync_run",
]
