"""Tests for the Godot RL Agents adapter.

A Godot game cannot run in CI, so ``FakeGodotGame`` plays the game's side of
the protocol over a real TCP socket, following the plugin's ``sync.gd``: it
connects to the Python server, reads the handshake (no reply), answers
``env_info``, and replies to ``reset`` / ``action`` / ``call`` / ``close`` with
StreamPeer framing (4-byte little-endian length, UTF-8 JSON) and hex-encoded
``*2d*`` image observations.
"""

from __future__ import annotations

import json
import socket
import sys
import threading
import time
from pathlib import Path

import numpy as np
import pytest

gym = pytest.importorskip("gymnasium")

from simulusion.envs import make_env  # noqa: E402
from simulusion.envs.godot_env import (  # noqa: E402
    GodotClient,
    GodotProtocolError,
    GodotRLEnv,
    _launch_command,
    decode_godot_image,
    _platform_binary,
    make_godot_env,
)

# RGBCameraSensor3D declares [C, H, W] with C = 3 but sends Image.get_data():
# interleaved pixels, RGBA8 under the OpenGL compatibility renderer.
CAMERA = {"size": [3, 8, 8], "space": "box"}
VECTOR = {"size": [3], "space": "box"}


def _free_port() -> int:
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


class FakeGodotGame(threading.Thread):
    """The game side of the Godot RL Agents protocol (sync.gd semantics)."""

    def __init__(
        self,
        port,
        n_agents=1,
        action_space=None,
        observation_space=None,
        done_at=None,
        info=None,
        legacy_spaces=False,
        reply_type="step",
    ):
        super().__init__(daemon=True)
        self.port = port
        self.n_agents = n_agents
        self.action_space = action_space or {
            "move": {"action_type": "discrete", "size": 3}
        }
        self.observation_space = observation_space or {
            "obs": VECTOR,
            "camera_2d": CAMERA,
        }
        self.done_at = done_at
        self.info = info or {}
        self.legacy_spaces = legacy_spaces
        self.reply_type = reply_type
        self.messages: list[dict] = []
        self.actions: list[list[dict]] = []
        self.t = 0
        self.closed = threading.Event()
        self.error: BaseException | None = None
        self.start()

    # StreamPeer.put_string / get_string framing
    def _send(self, sock, message):
        payload = json.dumps(message).encode()
        sock.sendall(len(payload).to_bytes(4, "little") + payload)

    def _recv(self, sock):
        def exact(n):
            data = b""
            while len(data) < n:
                chunk = sock.recv(n - len(data))
                if not chunk:
                    raise ConnectionError
                data += chunk
            return data

        message = json.loads(exact(int.from_bytes(exact(4), "little")))
        self.messages.append(message)
        return message

    def _obs(self, agent):
        obs = {}
        for key, spec in self.observation_space.items():
            if "2d" in key:
                _, h, w = spec["size"]
                # R encodes agent and step, G and B are fixed, alpha is 255.
                pixel = [(10 * agent + self.t) % 256, 100, 200, 255]
                frame = np.tile(np.array(pixel, np.uint8), (h, w, 1))
                obs[key] = frame.tobytes().hex()
            else:
                obs[key] = [float(agent), float(self.t), -1.0][: spec["size"][0]]
        return obs

    def _all_obs(self):
        return [self._obs(i) for i in range(self.n_agents)]

    def run(self):
        try:
            deadline = time.time() + 10
            while True:
                try:
                    sock = socket.create_connection(
                        ("127.0.0.1", self.port), timeout=10
                    )
                    break
                except OSError:
                    if time.time() > deadline:
                        raise
                    time.sleep(0.02)
            with sock:
                assert self._recv(sock)["type"] == "handshake"
                assert self._recv(sock)["type"] == "env_info"
                spaces = (
                    (self.action_space, self.observation_space)
                    if self.legacy_spaces
                    else (
                        [self.action_space] * self.n_agents,
                        [self.observation_space] * self.n_agents,
                    )
                )
                self._send(
                    sock,
                    {
                        "type": "env_info",
                        "observation_space": spaces[1],
                        "action_space": spaces[0],
                        "n_agents": self.n_agents,
                        "agent_policy_names": ["shared_policy"] * self.n_agents,
                    },
                )
                while True:
                    message = self._recv(sock)
                    kind = message["type"]
                    if kind == "close":
                        break
                    if kind == "reset":
                        self.t = 0
                        self._send(
                            sock,
                            {
                                "type": "reset",
                                "obs": self._all_obs(),
                                "info": [{}] * self.n_agents,
                            },
                        )
                    elif kind == "call":
                        self._send(
                            sock,
                            {
                                "type": "call",
                                "returns": [message["method"]] * self.n_agents,
                            },
                        )
                    elif kind == "action":
                        self.actions.append(message["action"])
                        self.t += 1
                        done = self.done_at is not None and self.t >= self.done_at
                        self._send(
                            sock,
                            {
                                "type": self.reply_type,
                                "obs": self._all_obs(),
                                "reward": [0.5 * (i + 1) for i in range(self.n_agents)],
                                "done": [done] * self.n_agents,
                                "info": [dict(self.info) for _ in range(self.n_agents)],
                            },
                        )
        except BaseException as exc:  # surfaced by the tests
            self.error = exc
        finally:
            self.closed.set()


@pytest.fixture
def game_env():
    """Start a fake game, connect a GodotRLEnv to it, and clean both up."""
    made = []

    def factory(game_kwargs=None, **env_kwargs):
        port = _free_port()
        game = FakeGodotGame(port, **(game_kwargs or {}))
        env = GodotRLEnv(port=port, timeout=10, **env_kwargs)
        made.append((env, game))
        return env, game

    yield factory
    for env, game in made:
        env.close()
        game.closed.wait(5)
        assert game.error is None, game.error


class TestProtocol:
    def test_handshake_and_env_info(self, game_env):
        env, game = game_env()
        assert game.messages[0] == {
            "type": "handshake",
            "major_version": "0",
            "minor_version": "7",
        }
        assert game.messages[1] == {"type": "env_info"}
        assert env.num_agents == 1
        assert env.client.policy_names == ["shared_policy"]

    def test_legacy_single_space_env_info(self, game_env):
        env, _ = game_env({"n_agents": 2, "legacy_spaces": True})
        assert len(env.client.action_specs) == 2

    def test_close_sends_close(self, game_env):
        env, game = game_env()
        env.close()
        assert game.closed.wait(5)
        assert game.messages[-1] == {"type": "close"}
        env.close()  # idempotent

    def test_call(self, game_env):
        env, _ = game_env()
        assert env.client.call("get_info") == ["get_info"]

    def test_unexpected_reply_type(self, game_env):
        env, _ = game_env({"reply_type": "bogus"})
        env.reset()
        with pytest.raises(GodotProtocolError, match="'step'"):
            env.step(0)

    def test_timeout_without_a_game(self):
        with pytest.raises(TimeoutError, match="Godot editor"):
            GodotClient(port=_free_port(), timeout=0.2)


class TestObservations:
    def test_image_and_state(self, game_env):
        env, _ = game_env(size=(16, 16))
        assert set(env.observation_space.spaces) == {"image", "state"}
        assert env.image_key == "camera_2d"
        obs = env.reset()
        assert obs["image"].shape == (3, 16, 16) and obs["image"].dtype == np.uint8
        assert obs["state"].tolist() == [0.0, 0.0, -1.0]
        assert env.observation_space.contains(obs)
        assert env.render().shape == (8, 8, 3)  # alpha dropped

    def test_pixels_keep_their_channels(self, game_env):
        env, _ = game_env(size=(8, 8))
        image = env.reset()["image"]
        assert image[0].max() == image[0].min() == 0  # R: agent 0, step 0
        assert (image[1] == 100).all() and (image[2] == 200).all()
        assert env.step(0)[0]["image"][0, 0, 0] == 1

    def test_empty_camera_observation_is_explained(self, game_env):
        env, game = game_env()
        game._obs = lambda agent: {"obs": [0.0, 0.0, 0.0], "camera_2d": None}
        with pytest.raises(GodotProtocolError, match="show_window=True"):
            env.reset()

    def test_image_only(self, game_env):
        env, _ = game_env(include_state=False)
        assert set(env.reset()) == {"image"}

    def test_state_only_scene(self, game_env):
        env, _ = game_env({"observation_space": {"obs": VECTOR}})
        assert env.image_key is None
        obs = env.reset()
        assert set(obs) == {"state"} and obs["state"].dtype == np.float32
        assert env.render() is None

    def test_unknown_image_key(self):
        port = _free_port()
        game = FakeGodotGame(port)
        with pytest.raises(ValueError, match="image_key"):
            GodotRLEnv(port=port, timeout=10, image_key="nope")
        assert game.closed.wait(5), "the client was not closed on a bad argument"

    def test_agent_index_selects_the_agent(self, game_env):
        env, _ = game_env({"n_agents": 3}, agent_index=2)
        assert env.reset()["state"][0] == 2.0
        _, reward, _, _ = env.step(0)
        assert reward == 1.5

    def test_agent_index_out_of_range(self):
        port = _free_port()
        game = FakeGodotGame(port, n_agents=2)
        with pytest.raises(ValueError, match="agent_index"):
            GodotRLEnv(port=port, timeout=10, agent_index=2)
        assert game.closed.wait(5)


class TestImageDecoding:
    @pytest.mark.parametrize("channels", [3, 4])
    def test_channel_first_declaration_with_interleaved_bytes(self, channels):
        frame = np.zeros((36, 40, channels), np.uint8)
        frame[..., 0], frame[..., 1], frame[..., 2] = 1, 2, 3
        decoded = decode_godot_image(frame.tobytes().hex(), [3, 36, 40])
        assert decoded.shape == (36, 40, channels)
        assert (decoded[..., :3] == [1, 2, 3]).all()

    def test_hwc_declaration(self):
        frame = np.arange(6 * 5 * 3, dtype=np.uint8).reshape(6, 5, 3)
        assert (decode_godot_image(frame.tobytes().hex(), [6, 5, 3]) == frame).all()

    def test_grayscale(self):
        frame = np.arange(36, dtype=np.uint8).reshape(6, 6)
        assert decode_godot_image(frame.tobytes().hex(), [6, 6]).shape == (6, 6, 1)

    def test_size_mismatch(self):
        with pytest.raises(GodotProtocolError, match="does not fit"):
            decode_godot_image("00" * 10, [3, 36, 36])


class TestActions:
    def test_single_discrete_head_is_one_hot(self, game_env):
        env, game = game_env()
        assert getattr(env.action_space, "one_hot", False) and env.action_space.n == 3
        env.reset()
        action = np.array([-1, -1, 1], np.float32)
        _, _, _, info = env.step(action)
        assert game.actions[-1] == [{"move": 2}]
        assert info["executed_action"] == 2

    def test_joint_discrete_heads(self, game_env):
        heads = {
            "move": {"action_type": "discrete", "size": 3},
            "jump": {"action_type": "discrete", "size": 2},
        }
        env, game = game_env({"action_space": heads})
        assert env.action_space.n == 6
        assert env.action_names[5] == "move=2,jump=1"
        env.reset()
        env.step(3)  # unravel(3, (3, 2)) = (1, 1)
        assert game.actions[-1] == [{"move": 1, "jump": 1}]

    def test_mixed_heads_use_a_box(self, game_env):
        heads = {
            "steer": {"action_type": "continuous", "size": 2},
            "boost": {"action_type": "discrete", "size": 2},
            "gear": {"action_type": "discrete", "size": 3},
        }
        env, game = game_env({"action_space": heads})
        assert isinstance(env.action_space, gym.spaces.Box)
        assert env.action_space.shape == (6,)
        env.reset()
        env.step(np.array([0.25, 2.0, 0.1, -1.0, 0.9, 0.0], np.float32))
        sent = game.actions[-1][0]
        assert sent["steer"] == [0.25, 1.0]  # clipped to [-1, 1]
        assert sent["boost"] == 1 and sent["gear"] == 1

    def test_discrete_mode_rejects_continuous_heads(self):
        port = _free_port()
        FakeGodotGame(
            port, action_space={"steer": {"action_type": "continuous", "size": 2}}
        )
        with pytest.raises(ValueError, match="'box'"):
            GodotRLEnv(port=port, timeout=10, action_mode="discrete")

    def test_joint_action_cap(self):
        port = _free_port()
        FakeGodotGame(
            port,
            action_space={
                "a": {"action_type": "discrete", "size": 64},
                "b": {"action_type": "discrete", "size": 64},
            },
        )
        with pytest.raises(ValueError, match="max_joint_actions"):
            GodotRLEnv(port=port, timeout=10)

    def test_other_agents_get_noops(self, game_env):
        heads = {
            "steer": {"action_type": "continuous", "size": 2},
            "jump": {"action_type": "discrete", "size": 2},
        }
        env, game = game_env({"n_agents": 3, "action_space": heads}, agent_index=1)
        env.reset()
        env.step(np.array([0.5, -0.5, 1.0], np.float32))
        noop = {"steer": [0.0, 0.0], "jump": 0}
        assert game.actions[-1] == [noop, {"steer": [0.5, -0.5], "jump": 1}, noop]


class TestEpisodes:
    def test_step_contract(self, game_env):
        env, _ = game_env()
        env.reset()
        obs, reward, done, info = env.step(0)
        assert env.observation_space.contains(obs)
        assert isinstance(reward, float) and reward == 0.5 and done is False
        assert info["terminated"] is False and info["truncated"] is False
        assert info["discount"].dtype == np.float32 and info["discount"] == 1.0

    def test_done_is_a_termination(self, game_env):
        env, _ = game_env({"done_at": 2})
        env.reset()
        env.step(0)
        _, _, done, info = env.step(0)
        assert done and info["terminated"] and not info["truncated"]
        assert info["discount"] == 0.0

    def test_plugin_info_can_mark_truncation(self, game_env):
        env, _ = game_env({"done_at": 1, "info": {"TimeLimit.truncated": True}})
        env.reset()
        _, _, done, info = env.step(0)
        assert done and info["truncated"] and not info["terminated"]
        assert info["discount"] == 1.0

    def test_done_is_truncation_option(self, game_env):
        env, _ = game_env({"done_at": 1}, done_is_truncation=True)
        env.reset()
        _, _, done, info = env.step(0)
        assert done and info["truncated"] and not info["terminated"]

    def test_length_limit(self, game_env):
        env, _ = game_env(length=2)
        env.reset()
        assert env.step(0)[2] is False
        _, _, done, info = env.step(0)
        assert done and info["truncated"]
        env.reset()
        assert env.step(0)[2] is False

    def test_reset_resets_the_game(self, game_env):
        env, game = game_env()
        env.reset()
        env.step(0)
        assert env.reset()["state"][1] == 0.0
        assert [m["type"] for m in game.messages].count("reset") == 2


class TestFactories:
    def test_make_env_backend(self):
        port = _free_port()
        game = FakeGodotGame(port)
        env = make_env("editor", backend="godot", port=port, timeout=10)
        assert isinstance(env, GodotRLEnv)
        env.close()
        assert game.closed.wait(5)

    def test_dreamer_make_env(self):
        from simulusion.configs.dreamer_config import DreamerConfig
        from simulusion.models.dreamer import make_env as dreamer_make_env

        port = _free_port()
        game = FakeGodotGame(port)
        cfg = DreamerConfig()
        cfg.env_backend = "godot"
        cfg.env = "editor"
        cfg.godot_port = port
        cfg.action_repeat = 2
        env = dreamer_make_env(cfg)
        obs = env.reset()
        assert obs["image"].shape[0] == 3 and "state" in obs
        _, _, _, info = env.step(env.action_space.sample())
        assert "discount" in info
        assert len(game.actions) == 2  # action repeat
        env.close()
        assert game.closed.wait(5)

    def test_make_godot_env_editor_alias(self):
        port = _free_port()
        game = FakeGodotGame(port)
        make_godot_env("debug", port=port, timeout=10).close()
        assert game.closed.wait(5)


class TestLaunch:
    def test_launch_command_matches_godot_rl(self, tmp_path):
        binary = tmp_path / "Game.x86_64"
        command = _launch_command(
            binary,
            port=11009,
            seed=3,
            show_window=False,
            framerate=30,
            action_repeat=4,
            speedup=8,
            extra_args={"level": 2},
            godot_flags=("--rendering-driver", "opengl3"),
        )
        assert command == [
            str(binary),
            "--rendering-driver",
            "opengl3",
            "--port=11009",
            "--env_seed=3",
            "--disable-render-loop",
            "--headless",
            "--fixed-fps",
            "30",
            "--action_repeat=4",
            "--speedup=8",
            "--level=2",
        ]

    def test_windowed_launch_omits_headless(self, tmp_path):
        command = _launch_command(
            tmp_path / "Game.exe",
            port=1,
            seed=0,
            show_window=True,
            framerate=None,
            action_repeat=None,
            speedup=None,
            extra_args={},
        )
        assert "--headless" not in command

    def test_platform_suffix_is_added(self, tmp_path):
        suffix = {"win32": ".exe", "darwin": ".app"}.get(sys.platform, ".x86_64")
        (tmp_path / f"BallChase{suffix}").write_bytes(b"")
        assert (
            _platform_binary(tmp_path / "BallChase") == tmp_path / f"BallChase{suffix}"
        )

    def test_missing_binary(self, tmp_path):
        with pytest.raises(FileNotFoundError, match="No exported Godot game"):
            _platform_binary(Path(tmp_path) / "Nope")

    def test_launched_game_connects(self, tmp_path):
        """GodotClient launches the binary with the protocol arguments and talks to it."""
        script = tmp_path / "fake_game.py"
        script.write_text(
            "import json, socket, sys\n"
            "args = dict(a[2:].split('=', 1) for a in sys.argv[1:] if '=' in a)\n"
            "s = socket.create_connection(('127.0.0.1', int(args['port'])))\n"
            "def recv():\n"
            "    n = int.from_bytes(s.recv(4), 'little'); d = b''\n"
            "    while len(d) < n: d += s.recv(n - len(d))\n"
            "    return json.loads(d)\n"
            "def send(m):\n"
            "    p = json.dumps(m).encode(); s.sendall(len(p).to_bytes(4, 'little') + p)\n"
            "recv(); recv()\n"
            "send({'type': 'env_info', 'n_agents': 1, 'agent_policy_names': [args['env_seed']],\n"
            "      'action_space': {'a': {'action_type': 'discrete', 'size': 2}},\n"
            "      'observation_space': {'obs': {'size': [1], 'space': 'box'}}})\n"
            "recv()\n"
        )
        if sys.platform == "win32":
            launcher = tmp_path / "game.cmd"
            launcher.write_text(f'@"{sys.executable}" "{script}" %*\n')
        else:
            launcher = tmp_path / "game.sh"
            launcher.write_text(f'#!/bin/sh\nexec "{sys.executable}" "{script}" "$@"\n')
            launcher.chmod(0o755)
        client = GodotClient(launcher, port=_free_port(), seed=5, timeout=20)
        try:
            assert client.policy_names == ["5"]  # --env_seed reached the game
            assert client.proc is not None
        finally:
            client.close()
        assert client.proc is None
