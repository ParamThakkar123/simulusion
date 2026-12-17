"""``status.json``: what a run is doing right now, for tools that watch it.

The trainer rewrites the file as it goes, so a reader in another process (the
platform report, :mod:`simulusion.training.report`) can tell a live run from a
finished, interrupted or crashed one without touching the training process.
"""

from __future__ import annotations

import json
import logging
import os
import time
import traceback
from pathlib import Path
from typing import Any, Optional

logger = logging.getLogger(__name__)

STATUS_NAME = "status.json"
#: Seconds between heartbeats while training.
HEARTBEAT_S = 5.0


class RunStatus:
    """Writes a run's ``status.json``.

    Args:
        run_dir: The run directory.
        unit: What progress counts (``"steps"``, ``"env_steps"``, ``"epochs"``).
    """

    def __init__(self, run_dir: str | Path, unit: str) -> None:
        self.path = Path(run_dir) / STATUS_NAME
        now = time.time()
        self.data: dict[str, Any] = {
            "state": "running",
            "progress": 0,
            "budget": None,
            "unit": unit,
            "started": now,
            "start_progress": 0,
            "updated": now,
        }
        self._last_write = 0.0

    def start(self, progress: int, budget: int) -> None:
        """Training begins at ``progress`` (not 0 when resumed), towards ``budget``."""
        self.data.update(
            progress=int(progress),
            start_progress=int(progress),
            budget=int(budget),
            started=time.time(),
        )
        self._write()

    def heartbeat(self, progress: int) -> None:
        """Record progress; writes at most every :data:`HEARTBEAT_S` seconds."""
        self.data["progress"] = int(progress)
        if time.time() - self._last_write >= HEARTBEAT_S:
            self._write()

    def finish(self, state: str, error: Optional[BaseException] = None) -> None:
        """The run ended: ``"finished"``, ``"interrupted"`` or ``"failed"``."""
        self.data["state"] = state
        if error is not None:
            self.data["error"] = f"{type(error).__name__}: {error}"
            self.data["traceback"] = "".join(traceback.format_exception(error))
        # A reader holding the file open blocks the rename on Windows. A lost
        # heartbeat does not matter; the final state does.
        for _ in range(20):
            if self._write():
                return
            time.sleep(0.05)
        logger.warning("Could not write the final state to %s.", self.path)

    def _write(self) -> bool:
        self._last_write = self.data["updated"] = time.time()
        staging = self.path.with_name(f".{self.path.name}.tmp")
        try:
            staging.write_text(json.dumps(self.data, indent=2) + "\n", encoding="utf-8")
            os.replace(staging, self.path)
        except OSError:
            return False
        return True


__all__ = ["HEARTBEAT_S", "STATUS_NAME", "RunStatus"]
