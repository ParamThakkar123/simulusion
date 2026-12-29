"""Godot adapter for Simulusion agents, via the Godot RL Agents protocol.

`Godot RL Agents <https://github.com/edbeeching/godot_rl_agents>`_ (Beeching et
al., 2021) is the standard way to train on games made in the Godot engine: the
game adds the plugin's ``Sync`` node and one ``AIController`` per agent, and a
Python trainer drives it over TCP. Example environments (BallChase, JumperHard,
FlyBy, ...) are published on the Hugging Face Hub.

This module speaks that protocol directly instead of importing the
``godot-rl`` package, whose ``gymnasium<=1.0.0`` and Stable-Baselines3 pins
conflict with Simulusion's dependencies. The wire format is the one
``godot_rl.core.godot_env.GodotEnv`` uses (protocol 0.7, godot-rl 0.8):

* Python listens on ``127.0.0.1:port``; the game connects to it, either a
  binary Simulusion launches or the Godot editor after pressing Play;
* every message is a 4-byte little-endian length then UTF-8 JSON;
* ``handshake`` -> ``env_info`` (agents, action and observation spaces) ->
  ``reset`` / ``action`` round trips -> ``close``;
* observation keys containing ``2d`` are images, sent hex-encoded.

One Godot process often hosts several agents (``n_agents``).
:class:`GodotRLEnv` controls one of them (``agent_index``) and sends the
others a no-op action, so any exported game works as a single-agent
environment. Build the scene with one ``AIController`` for best throughput.

Observations follow Simulusion's contract: ``"image"`` (``(3, H, W)`` uint8)
from the first ``*2d*`` key (an ``RGBCameraSensor``), and ``"state"`` (float32)
from the remaining keys. A scene without a camera sensor yields ``"state"``
only, for state-based world models. Actions are one-hot when every action
head is discrete (the joint choice), otherwise a ``Box[-1, 1]`` where
continuous heads take their slice, binary heads a threshold at 0, and wider
discrete heads an argmax over their slice.

The protocol reports ``done`` without separating termination from truncation
(an ``AIController``'s ``reset_after`` step limit also sets it). ``done`` is
treated as a termination unless the plugin's per-agent info says
``truncated`` / ``TimeLimit.truncated``, or ``done_is_truncation=True``.
"""

from __future__ import annotations

import json
import os
import socket
import subprocess
import sys
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np

from simulusion.envs._actions import clip_box_action, encode_discrete_action
from simulusion.envs._contract import finalize_step_info
from simulusion.envs._images import to_chw_uint8, to_hwc_uint8

#: Protocol version sent in the handshake; the plugin checks the major version.
GODOT_PROTOCOL_VERSION = ("0", "7")
#: The port the Godot RL Agents plugin connects to by default.
GODOT_DEFAULT_PORT = 11008

_PLATFORM_SUFFIX = {"linux": ".x86_64", "darwin": ".app", "win32": ".exe"}


class GodotProtocolError(RuntimeError):
    """The game sent something the Godot RL Agents protocol does not allow."""


def _platform_binary(env_path: str | os.PathLike[str]) -> Path:
    """Resolve an exported game path, adding the platform suffix when missing."""
    path = Path(env_path)
    if path.exists():
        return path
    suffix = _PLATFORM_SUFFIX.get(
        "linux" if sys.platform.startswith("linux") else sys.platform
    )
    if suffix and path.suffix != suffix:
        candidate = path.with_suffix(suffix)
        if candidate.exists():
            return candidate
    raise FileNotFoundError(
        f"No exported Godot game at {path}"
        + (f" (also tried {path.with_suffix(suffix)})" if suffix else "")
        + "."
    )


def _launch_command(
    binary: Path,
    *,
    port: int,
    seed: int,
    show_window: bool,
    framerate: int | None,
    action_repeat: int | None,
    speedup: float | None,
    extra_args: Mapping[str, Any],
    godot_flags: Sequence[str] = (),
) -> list[str]:
    """The command line godot-rl uses; ``Sync`` parses the ``--key=value`` args.

    ``godot_flags`` are passed verbatim before them, for engine options such as
    ``("--rendering-driver", "opengl3")``.
    """
    if sys.platform == "darwin" and binary.suffix == ".app":
        inner = binary / "Contents" / "MacOS" / binary.stem
        binary = inner if inner.exists() else binary
    command = [str(binary), *[str(flag) for flag in godot_flags]]
    command += [f"--port={port}", f"--env_seed={seed}"]
    if not show_window:
        command += ["--disable-render-loop", "--headless"]
    if framerate is not None:
        command += ["--fixed-fps", str(int(framerate))]
    if action_repeat is not None:
        command.append(f"--action_repeat={int(action_repeat)}")
    if speedup is not None:
        command.append(f"--speedup={speedup}")
    command += [f"--{key}={value}" for key, value in extra_args.items()]
    return command


def decode_godot_image(hex_string: str, shape: Sequence[int]) -> np.ndarray:
    """Decode a camera observation into an ``(H, W, C)`` uint8 array.

    The plugin's camera sensors send ``Image.get_data()``: interleaved pixels,
    row-major, as hex. They declare the shape channel-first, ``[C, H, W]``,
    and ``C`` is 3 unless the viewport is transparent, while the renderer can
    still hand back RGBA8 (the OpenGL compatibility renderer does). So the
    height and width come from the declared shape and the channel count from
    the buffer length. Reshaping the buffer straight to ``[C, H, W]``, as
    godot-rl does, mixes the channels up, or fails when the counts differ.
    A shape that does not look like an image is honoured as declared.
    """
    data = np.frombuffer(bytes.fromhex(hex_string), dtype=np.uint8)
    dims = tuple(int(d) for d in shape)
    if len(dims) == 3 and dims[0] in (1, 3, 4) and dims[-1] not in (1, 3, 4):
        height, width = dims[1], dims[2]
    elif len(dims) == 3:
        height, width = dims[0], dims[1]
    elif len(dims) == 2:
        height, width = dims
    else:
        return data.reshape(dims)
    pixels = height * width
    if pixels and data.size % pixels == 0 and data.size // pixels in (1, 3, 4):
        return data.reshape(height, width, data.size // pixels)
    try:
        return data.reshape(dims)
    except ValueError as exc:
        raise GodotProtocolError(
            f"Camera observation of {data.size} bytes does not fit the declared "
            f"shape {list(dims)}."
        ) from exc


class GodotClient:
    """The Python end of the Godot RL Agents protocol.

    Listens on ``127.0.0.1:port``, optionally launches an exported game, accepts
    its connection, and exchanges the protocol's JSON messages. Use it directly
    for multi-agent control; :class:`GodotRLEnv` wraps it for single-agent use.

    Args:
        env_path: Exported game binary. ``None`` waits for the Godot editor:
            press Play in a scene with a ``Sync`` node.
        port: TCP port the game connects to.
        seed: Passed to the game as ``--env_seed``.
        show_window: Render a window; ``False`` runs ``--headless``.
        framerate, action_repeat, speedup: The plugin's ``Sync`` options.
        timeout: Seconds to wait for the game to connect, and for each reply.
        launch_args: Extra ``--key=value`` arguments for the game.
        godot_flags: Engine command-line flags passed verbatim, e.g.
            ``("--rendering-driver", "opengl3")`` on machines without Vulkan.

    Camera sensors (``RGBCameraSensor``) need rendering, so a game whose agents
    observe images must run with ``show_window=True``: ``--headless`` makes
    Godot send empty camera observations. On a server, run under a virtual
    display (``xvfb-run``).
    """

    def __init__(
        self,
        env_path: str | os.PathLike[str] | None = None,
        port: int = GODOT_DEFAULT_PORT,
        seed: int = 0,
        show_window: bool = False,
        framerate: int | None = None,
        action_repeat: int | None = None,
        speedup: float | None = None,
        timeout: float = 60.0,
        launch_args: Mapping[str, Any] | None = None,
        godot_flags: Sequence[str] = (),
    ) -> None:
        self.port = int(port)
        self.timeout = float(timeout)
        self.proc: subprocess.Popen[bytes] | None = None
        self._connection: socket.socket | None = None
        self._closed = False

        # Listen before launching so the game never races the bind.
        server = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        server.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        try:
            server.bind(("127.0.0.1", self.port))
            server.listen(1)
            server.settimeout(self.timeout)
            if env_path is not None:
                command = _launch_command(
                    _platform_binary(env_path),
                    port=self.port,
                    seed=int(seed),
                    show_window=bool(show_window),
                    framerate=framerate,
                    action_repeat=action_repeat,
                    speedup=speedup,
                    extra_args=dict(launch_args or {}),
                    godot_flags=tuple(godot_flags),
                )
                self.proc = subprocess.Popen(command, start_new_session=True)
            try:
                connection, _address = server.accept()
            except socket.timeout as exc:
                self._kill_process()
                where = (
                    f"the game at {env_path}"
                    if env_path is not None
                    else "the Godot editor (press Play in a scene with a Sync node)"
                )
                raise TimeoutError(
                    f"No Godot connection on port {self.port} within "
                    f"{self.timeout:g}s from {where}."
                ) from exc
        finally:
            server.close()
        connection.settimeout(self.timeout)
        connection.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        self._connection = connection

        major, minor = GODOT_PROTOCOL_VERSION
        self.send({"type": "handshake", "major_version": major, "minor_version": minor})
        self.send({"type": "env_info"})
        info = self.receive("env_info")
        self.num_agents = int(info["n_agents"])
        action_spaces = info["action_space"]
        observation_spaces = info["observation_space"]
        # Older plugins send one space for all agents; newer ones a list.
        if isinstance(action_spaces, Mapping):
            action_spaces = [action_spaces] * self.num_agents
        if isinstance(observation_spaces, Mapping):
            observation_spaces = [observation_spaces] * self.num_agents
        self.action_specs: list[OrderedDict[str, dict[str, Any]]] = [
            OrderedDict((k, dict(v)) for k, v in spec.items()) for spec in action_spaces
        ]
        self.observation_specs: list[OrderedDict[str, dict[str, Any]]] = [
            OrderedDict((k, dict(v)) for k, v in spec.items())
            for spec in observation_spaces
        ]
        self.policy_names = list(
            info.get("agent_policy_names", ["shared_policy"] * self.num_agents)
        )

    # -- wire format ---------------------------------------------------------

    def _recv_exact(self, size: int) -> bytes:
        assert self._connection is not None
        chunks = bytearray()
        while len(chunks) < size:
            try:
                chunk = self._connection.recv(size - len(chunks))
            except socket.timeout as exc:
                raise TimeoutError(
                    f"Godot did not reply within {self.timeout:g}s."
                ) from exc
            if not chunk:
                raise ConnectionError("The Godot game closed the connection.")
            chunks.extend(chunk)
        return bytes(chunks)

    def send(self, message: Mapping[str, Any]) -> None:
        """Send one JSON message, length-prefixed."""
        if self._connection is None:
            raise RuntimeError("The Godot connection is closed.")
        payload = json.dumps(message).encode("utf-8")
        self._connection.sendall(len(payload).to_bytes(4, "little") + payload)

    def receive(self, expected_type: str | None = None) -> dict[str, Any]:
        """Receive one JSON message, optionally checking its ``type``."""
        size = int.from_bytes(self._recv_exact(4), "little")
        message = json.loads(self._recv_exact(size).decode("utf-8"))
        if expected_type is not None and message.get("type") != expected_type:
            raise GodotProtocolError(
                f"Expected a {expected_type!r} message from Godot, got "
                f"{message.get('type')!r}."
            )
        return message

    # -- protocol ------------------------------------------------------------

    def _decode_observations(self, observations: Sequence[Any]) -> list[dict[str, Any]]:
        decoded = []
        for agent, obs in enumerate(observations):
            spec = self.observation_specs[min(agent, len(self.observation_specs) - 1)]
            agent_obs: dict[str, Any] = {}
            for key, value in dict(obs).items():
                is_image = "2d" in key and spec.get(key, {}).get("space") == "box"
                if is_image and not isinstance(value, str):
                    raise GodotProtocolError(
                        f"The game sent an empty camera observation for {key!r}. "
                        "Camera sensors need rendering: launch with "
                        "show_window=True (Godot's --headless renders nothing), "
                        "under xvfb-run on a machine without a display."
                    )
                if is_image:
                    shape = tuple(int(d) for d in spec[key]["size"])
                    agent_obs[key] = decode_godot_image(value, shape)
                else:
                    agent_obs[key] = value
            decoded.append(agent_obs)
        return decoded

    def reset(self) -> list[dict[str, Any]]:
        """Reset every agent; returns one observation dict per agent."""
        self.send({"type": "reset"})
        return self._decode_observations(self.receive("reset")["obs"])

    def step(
        self, actions: Sequence[Mapping[str, Any]]
    ) -> tuple[list[dict[str, Any]], list[float], list[bool], list[dict[str, Any]]]:
        """Send one action dict per agent; returns per-agent obs, reward, done, info."""
        if len(actions) != self.num_agents:
            raise ValueError(
                f"The game has {self.num_agents} agents; got {len(actions)} actions."
            )
        self.send({"type": "action", "action": [dict(a) for a in actions]})
        reply = self.receive("step")
        done = [bool(d) for d in reply["done"]]
        info = reply.get("info") or [{} for _ in done]
        return (
            self._decode_observations(reply["obs"]),
            [float(r) for r in reply["reward"]],
            done,
            [dict(i or {}) for i in info],
        )

    def call(self, method: str) -> Any:
        """Call a method on every ``AIController`` (the protocol's ``call``)."""
        self.send({"type": "call", "method": str(method)})
        return self.receive("call").get("returns")

    def _kill_process(self) -> None:
        if self.proc is not None and self.proc.poll() is None:
            self.proc.terminate()
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                self.proc.kill()
        self.proc = None

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        if self._connection is not None:
            try:
                self.send({"type": "close"})
            except OSError:
                pass
            self._connection.close()
            self._connection = None
        if self.proc is not None:
            try:
                self.proc.wait(timeout=5)
            except subprocess.TimeoutExpired:
                pass
        self._kill_process()


class _ActionCodec:
    """Maps between an agent action vector and Godot's per-head action dict."""

    def __init__(
        self, spec: Mapping[str, Mapping[str, Any]], mode: str, max_joint: int
    ):
        self.heads: list[tuple[str, str, int]] = []
        for key, head in spec.items():
            kind = str(head["action_type"])
            if kind not in ("discrete", "continuous"):
                raise ValueError(f"Unsupported Godot action type {kind!r} for {key!r}.")
            self.heads.append((key, kind, int(head["size"])))
        if not self.heads:
            raise ValueError("The Godot agent declares no actions.")
        all_discrete = all(kind == "discrete" for _, kind, _ in self.heads)
        if mode == "auto":
            mode = "discrete" if all_discrete else "box"
        if mode == "discrete":
            if not all_discrete:
                raise ValueError(
                    "action_mode='discrete' needs every Godot action head to be "
                    "discrete; this agent has continuous ones. Use 'box'."
                )
            sizes = [size for _, _, size in self.heads]
            joint = int(np.prod(sizes))
            if joint > max_joint:
                raise ValueError(
                    f"The joint discrete action has {joint} choices (heads {sizes}), "
                    f"over max_joint_actions={max_joint}. Use action_mode='box'."
                )
            self.num_actions = joint
            self._sizes = sizes
        elif mode == "box":
            widths = []
            for _, kind, size in self.heads:
                widths.append(
                    size if kind == "continuous" else (1 if size == 2 else size)
                )
            self.dim = int(sum(widths))
            self._widths = widths
        else:
            raise ValueError(
                f"action_mode must be 'auto', 'discrete' or 'box'; got {mode!r}."
            )
        self.mode = mode

    def noop(self) -> dict[str, Any]:
        return {
            key: (0 if kind == "discrete" else [0.0] * size)
            for key, kind, size in self.heads
        }

    def names(self) -> list[str]:
        if self.mode != "discrete":
            return []
        names = []
        for combo in np.ndindex(*self._sizes):
            names.append(
                ",".join(f"{key}={c}" for (key, _, _), c in zip(self.heads, combo))
            )
        return names

    def decode(self, action: Any) -> tuple[dict[str, Any], Any, Any]:
        """Return ``(godot action dict, model action, executed action)``."""
        if self.mode == "discrete":
            index, encoded = encode_discrete_action(action, self.num_actions)
            combo = np.unravel_index(index, self._sizes)
            choice = {key: int(c) for (key, _, _), c in zip(self.heads, combo)}
            return choice, encoded, index
        clipped = clip_box_action(
            action, -np.ones(self.dim, np.float32), np.ones(self.dim, np.float32)
        )
        native: dict[str, Any] = {}
        offset = 0
        for (key, kind, size), width in zip(self.heads, self._widths):
            part = clipped[offset : offset + width]
            offset += width
            if kind == "continuous":
                native[key] = [float(v) for v in part]
            elif size == 2:
                native[key] = int(part[0] > 0.0)
            else:
                native[key] = int(np.argmax(part))
        return native, clipped.copy(), native


class GodotRLEnv:
    """One agent of a Godot RL Agents game, as a Simulusion environment.

    Args:
        env_path: Exported game binary; ``None`` waits for the Godot editor.
        port: TCP port for the protocol (11008 is the plugin's default). Use a
            distinct port per concurrent environment.
        seed: Game seed (``--env_seed``) and action-space seed.
        size: Output image size ``(height, width)``.
        agent_index: Which ``AIController`` to control; the others receive
            no-op actions.
        image_key: Observation key holding the camera image. Defaults to the
            first key containing ``2d``.
        include_state: Emit the non-image keys as ``"state"``. Always on when
            the agent has no image key.
        action_mode: ``"auto"`` (one-hot if every head is discrete, else box),
            ``"discrete"`` or ``"box"``.
        max_joint_actions: Upper bound for the joint discrete action count.
        length: Optional step limit per episode, reported as a truncation.
        done_is_truncation: Treat Godot's ``done`` as a truncation (discount 1),
            for games whose only episode end is the ``reset_after`` step limit.
        show_window, framerate, action_repeat, speedup, timeout, launch_args,
        godot_flags: Forwarded to :class:`GodotClient`. Image observations
            need ``show_window=True``; see :class:`GodotClient`.
        client: An already-connected :class:`GodotClient` (or a test double).
    """

    def __init__(
        self,
        env_path: str | os.PathLike[str] | None = None,
        port: int = GODOT_DEFAULT_PORT,
        seed: int = 0,
        size: tuple[int, int] = (64, 64),
        agent_index: int = 0,
        image_key: str | None = None,
        include_state: bool = True,
        action_mode: str = "auto",
        max_joint_actions: int = 1024,
        length: int | None = None,
        done_is_truncation: bool = False,
        show_window: bool = False,
        framerate: int | None = None,
        action_repeat: int | None = None,
        speedup: float | None = None,
        timeout: float = 60.0,
        launch_args: Mapping[str, Any] | None = None,
        godot_flags: Sequence[str] = (),
        client: Any | None = None,
    ) -> None:
        from simulusion.envs._spaces import OneHotActionSpace, image_space
        from simulusion.utils.gym_compat import gym

        self._seed = int(seed)
        self._size = (int(size[0]), int(size[1]))
        self._length = None if length is None else int(length)
        self._done_is_truncation = bool(done_is_truncation)
        self._client: Any = client or GodotClient(
            env_path,
            port=port,
            seed=self._seed,
            show_window=show_window,
            framerate=framerate,
            action_repeat=action_repeat,
            speedup=speedup,
            timeout=timeout,
            launch_args=launch_args,
            godot_flags=godot_flags,
        )
        try:
            num_agents = int(self._client.num_agents)
            if not 0 <= int(agent_index) < num_agents:
                raise ValueError(
                    f"agent_index {agent_index} out of range for {num_agents} agents."
                )
            self.agent_index = int(agent_index)
            obs_spec = self._client.observation_specs[self.agent_index]
            self._codecs = [
                _ActionCodec(spec, str(action_mode).lower(), int(max_joint_actions))
                for spec in self._client.action_specs
            ]
            codec = self._codecs[self.agent_index]

            if image_key is None:
                image_key = next(
                    (
                        k
                        for k, v in obs_spec.items()
                        if "2d" in k and v["space"] == "box"
                    ),
                    None,
                )
            elif image_key not in obs_spec:
                raise ValueError(
                    f"image_key {image_key!r} not in the agent's observations "
                    f"{list(obs_spec)}."
                )
            self.image_key = image_key
            self._state_keys = [k for k in obs_spec if k != image_key]
            self._state_sizes = [
                1
                if obs_spec[k]["space"] == "discrete"
                else int(np.prod(obs_spec[k]["size"]))
                for k in self._state_keys
            ]
            self._emit_state = bool(self._state_keys) and (
                include_state or image_key is None
            )
            if image_key is None and not self._state_keys:
                raise ValueError("The Godot agent declares no observations.")
        except Exception:
            self._client.close()
            raise

        spaces: dict[str, Any] = {}
        if image_key is not None:
            spaces["image"] = image_space(self._size)
        if self._emit_state:
            spaces["state"] = gym.spaces.Box(
                -np.inf, np.inf, (int(sum(self._state_sizes)),), dtype=np.float32
            )
        self._observation_space = gym.spaces.Dict(spaces)
        if codec.mode == "discrete":
            self._action_space: Any = OneHotActionSpace(
                codec.num_actions, seed=self._seed
            )
        else:
            self._action_space = gym.spaces.Box(
                -1.0, 1.0, (codec.dim,), dtype=np.float32, seed=self._seed
            )
        self._last_frame: np.ndarray | None = None
        self._steps = 0

    @property
    def observation_space(self) -> Any:
        return self._observation_space

    @property
    def action_space(self) -> Any:
        return self._action_space

    @property
    def num_agents(self) -> int:
        return int(self._client.num_agents)

    @property
    def action_names(self) -> list[str]:
        """Joint discrete action names (``head=value,...``); empty in box mode."""
        return self._codecs[self.agent_index].names()

    @property
    def client(self) -> Any:
        """The underlying :class:`GodotClient`, e.g. for :meth:`GodotClient.call`."""
        return self._client

    def _observe(self, agent_obs: Mapping[str, Any]) -> dict[str, np.ndarray]:
        observation: dict[str, np.ndarray] = {}
        if self.image_key is not None:
            frame = np.asarray(agent_obs[self.image_key])
            if frame.ndim == 2:
                frame = frame[:, :, None]
            self._last_frame = to_hwc_uint8(frame)
            observation["image"] = to_chw_uint8(self._last_frame, self._size)
        if self._emit_state:
            parts = [
                np.asarray(agent_obs[key], dtype=np.float32).reshape(-1)
                for key in self._state_keys
            ]
            observation["state"] = np.concatenate(parts).astype(np.float32)
        return observation

    def reset(self, seed: int | None = None) -> dict[str, np.ndarray]:
        if seed is not None:
            # The game's seed is fixed at launch (--env_seed); reseed the
            # action space so sampling is reproducible.
            self._seed = int(seed)
            self._action_space.seed(self._seed)
        observations = self._client.reset()
        self._steps = 0
        return self._observe(observations[self.agent_index])

    def step(
        self, action: Any
    ) -> tuple[dict[str, np.ndarray], float, bool, dict[str, Any]]:
        native, model_action, executed = self._codecs[self.agent_index].decode(action)
        actions = [codec.noop() for codec in self._codecs]
        actions[self.agent_index] = native
        observations, rewards, dones, infos = self._client.step(actions)
        i = self.agent_index
        self._steps += 1
        info = dict(infos[i])
        godot_done = bool(dones[i])
        flagged = bool(info.get("truncated", info.get("TimeLimit.truncated", False)))
        truncated_by_game = godot_done and (flagged or self._done_is_truncation)
        terminated = godot_done and not truncated_by_game
        time_up = self._length is not None and self._steps >= self._length
        truncated = truncated_by_game or (time_up and not terminated)
        done = terminated or truncated
        info = finalize_step_info(
            info,
            done=done,
            terminated=terminated,
            truncated=truncated,
            discount=np.array(0.0 if terminated else 1.0, np.float32),
        )
        info["action"] = model_action
        info["executed_action"] = executed
        return self._observe(observations[i]), float(rewards[i]), done, info

    def render(self, *args: Any, **kwargs: Any) -> np.ndarray | None:
        if self.image_key is None:
            return None
        if self._last_frame is None:
            raise RuntimeError("No frame available. Call reset() before render().")
        return self._last_frame.copy()

    def close(self) -> None:
        self._client.close()


def make_godot_env(env_id: str | None = None, **kwargs: Any) -> GodotRLEnv:
    """Create a Godot environment from an exported game.

    ``env_id`` is the path to the exported binary (``"envs/BallChase"`` picks
    up the platform suffix), or ``None`` / ``"editor"`` to wait for the Godot
    editor's Play button.
    """
    if env_id is not None and str(env_id).lower() in ("editor", "debug"):
        env_id = None
    return GodotRLEnv(env_id, **kwargs)


__all__ = [
    "GODOT_DEFAULT_PORT",
    "GODOT_PROTOCOL_VERSION",
    "GodotClient",
    "GodotProtocolError",
    "GodotRLEnv",
    "decode_godot_image",
    "make_godot_env",
]
