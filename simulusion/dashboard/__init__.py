"""A local web dashboard for training runs: ``simulusion dashboard [DIR ...]``.

It reads the files every run already writes (``metrics.jsonl``,
``status.json``, ``config.yaml``, ``train.log``, ``rollouts/``) and never
writes to a run directory, so it is safe to open on a live run. It needs
nothing beyond the standard library and PyYAML, and does not import PyTorch.
"""

from simulusion.dashboard.runs import RunStore
from simulusion.dashboard.server import DashboardServer, serve

__all__ = ["DashboardServer", "RunStore", "serve"]
