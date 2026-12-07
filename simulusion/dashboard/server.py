"""The dashboard's HTTP server: static files plus a small read-only JSON API."""

from __future__ import annotations

import errno
import gzip
import json
import logging
import math
import os
import webbrowser
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any, Optional, Sequence
from urllib.parse import parse_qs, urlsplit

from simulusion.dashboard.runs import RunStore

logger = logging.getLogger(__name__)

STATIC = Path(__file__).resolve().parent / "static"
DEFAULT_PORT = 7788
_TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".svg": "image/svg+xml",
}
_LOOPBACK = {"127.0.0.1", "localhost", "::1"}


class DashboardServer(ThreadingHTTPServer):
    """Serves the runs under ``roots`` on ``host:port`` (port 0 picks one)."""

    daemon_threads = True
    # On Windows SO_REUSEADDR lets a second server take a port in use, and the
    # two then split the requests between them.
    allow_reuse_address = os.name != "nt"

    def __init__(
        self,
        roots: Sequence[str | Path],
        host: str = "127.0.0.1",
        port: int = DEFAULT_PORT,
    ) -> None:
        self.store = RunStore(roots)
        self.local_only = host in _LOOPBACK
        super().__init__((host, port), _Handler)

    @property
    def url(self) -> str:
        host = str(self.server_address[0])
        shown = "localhost" if host in ("127.0.0.1", "0.0.0.0") else host
        return f"http://{shown}:{self.server_address[1]}"


class _Handler(BaseHTTPRequestHandler):
    server: DashboardServer

    def do_GET(self) -> None:
        # A page on another site can point its own domain at 127.0.0.1 and
        # read a local server through it. Its Host header gives it away.
        host = urlsplit(f"//{self.headers.get('Host', '')}").hostname
        if self.server.local_only and host not in _LOOPBACK:
            self._error(HTTPStatus.FORBIDDEN, "Unexpected Host header.")
            return
        url = urlsplit(self.path)
        query = {k: v[0] for k, v in parse_qs(url.query).items()}
        try:
            if url.path.startswith("/api/"):
                self._api(url.path[5:], query)
            else:
                self._static(url.path)
        except (BrokenPipeError, ConnectionError):
            pass  # the browser navigated away
        except ValueError as exc:
            self._error(HTTPStatus.BAD_REQUEST, str(exc))

    def _api(self, name: str, query: dict[str, str]) -> None:
        store = self.server.store
        if name == "runs":
            runs = [run.summary() for run in store.runs()]
            runs.sort(key=lambda r: r["updated"], reverse=True)
            self._json({"runs": runs, "roots": [str(r) for r in store.roots]})
            return
        run = store.get(query.get("run", ""))
        if run is None:
            self._error(HTTPStatus.NOT_FOUND, "No such run.")
        elif name == "metrics":
            self._json(run.metrics(query.get("version", "")))
        elif name == "config":
            self._json(run.config())
        elif name == "logs":
            self._json(run.logs(int(query.get("tail", 256 * 1024))))
        elif name == "rollouts":
            self._json({"rollouts": run.rollouts()})
        elif name == "image":
            path = run.rollout_image(query.get("dir", ""), query.get("file", ""))
            if path is None:
                self._error(HTTPStatus.NOT_FOUND, "No such image.")
            else:
                self._send(path.read_bytes(), "image/png", cache="max-age=3600")
        else:
            self._error(HTTPStatus.NOT_FOUND, "No such endpoint.")

    def _static(self, path: str) -> None:
        name = path.lstrip("/") or "index.html"
        files = {p.name: p for p in STATIC.iterdir()}  # flat, so nothing escapes it
        if name not in files or files[name].suffix not in _TYPES:
            self._error(HTTPStatus.NOT_FOUND, "Not found.")
            return
        file = files[name]
        self._send(file.read_bytes(), _TYPES[file.suffix])

    # ------------------------------------------------------------ responses

    def _json(self, value: Any, status: HTTPStatus = HTTPStatus.OK) -> None:
        body = json.dumps(_finite(value), allow_nan=False, default=str).encode()
        self._send(body, "application/json", status)

    def _error(self, status: HTTPStatus, message: str) -> None:
        self._json({"error": message}, status)

    def _send(
        self,
        body: bytes,
        content_type: str,
        status: HTTPStatus = HTTPStatus.OK,
        cache: str = "no-cache",
    ) -> None:
        packed = (
            len(body) > 2048
            and content_type != "image/png"
            and "gzip" in self.headers.get("Accept-Encoding", "")
        )
        if packed:
            body = gzip.compress(body, compresslevel=3)
        self.send_response(status)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", cache)
        self.send_header("X-Content-Type-Options", "nosniff")
        self.send_header(
            "Content-Security-Policy",
            "default-src 'self'; style-src 'self' 'unsafe-inline'; "
            "frame-ancestors 'none'",
        )
        if packed:
            self.send_header("Content-Encoding", "gzip")
        self.end_headers()
        self.wfile.write(body)

    def log_message(self, format: str, *args: Any) -> None:
        logger.debug(format, *args)


def _finite(value: Any) -> Any:
    """``value`` with NaN and infinities as ``None``: browsers reject them."""
    if isinstance(value, float):
        return value if math.isfinite(value) else None
    if isinstance(value, dict):
        return {k: _finite(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [_finite(v) for v in value]
    return value


def serve(
    roots: Sequence[str | Path],
    *,
    host: str = "127.0.0.1",
    port: Optional[int] = None,
    open_browser: bool = False,
) -> None:
    """Serve the dashboard until interrupted.

    Args:
        roots: Directories holding runs.
        host: Address to listen on. The dashboard has no login, so anything
            but the default shows your runs to whoever can reach it.
        port: Port to listen on; ``None`` takes the first free one from 7788.
        open_browser: Open the dashboard in the default browser.
    """
    server = _bind(roots, host, port)
    print(f"Simulusion dashboard: {server.url}  (Ctrl+C to stop)", flush=True)
    if open_browser:
        webbrowser.open(server.url)
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()


def _bind(
    roots: Sequence[str | Path], host: str, port: Optional[int]
) -> DashboardServer:
    if port is not None:
        return DashboardServer(roots, host, port)
    for candidate in range(DEFAULT_PORT, DEFAULT_PORT + 20):
        try:
            return DashboardServer(roots, host, candidate)
        except OSError as exc:
            if exc.errno not in (errno.EADDRINUSE, errno.EACCES):
                raise
    return DashboardServer(roots, host, 0)


__all__ = ["DEFAULT_PORT", "DashboardServer", "serve"]
