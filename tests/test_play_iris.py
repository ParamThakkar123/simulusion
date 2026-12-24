"""IRIS in ``simulusion play`` (issue #183), headless, with a tiny real agent."""

from types import SimpleNamespace

import numpy as np
import pytest
import torch
from click.testing import CliRunner

pytest.importorskip("cv2", reason="play_iris imports OpenCV")
pytest.importorskip("gymnasium")

import cv2
from gymnasium.spaces import Discrete

from simulusion import cli
from simulusion.configs.iris_config import IRISConfig
from simulusion.inference import play_iris
from simulusion.models.iris_agent import IRISAgent

TAB, NONE = ord("\t"), -1
MEANINGS = ["NOOP", "FIRE", "RIGHT", "LEFT"]  # Breakout's


class Env:
    """An Atari-sized env that ends after ``length`` steps."""

    action_space = Discrete(4)

    def __init__(self, length=100):
        self.length, self.t, self.resets = length, 0, 0
        self.actions, self.seeds, self.closed = [], [], False
        self.unwrapped = SimpleNamespace(get_action_meanings=lambda: MEANINGS)

    def _obs(self):
        return np.full((210, 160, 3), 20 * (self.t % 10), dtype=np.uint8)

    def reset(self, seed=None):
        self.t, self.resets = 0, self.resets + 1
        self.seeds.append(seed)
        return self._obs(), {}

    def step(self, action):
        self.t += 1
        self.actions.append(int(action))
        return self._obs(), 1.0, self.t == self.length, False, {}

    def close(self):
        self.closed = True


def tiny_agent():
    torch.manual_seed(0)
    config = IRISConfig()
    for key, value in dict(
        vocab_size=32,
        tokens_per_frame=16,
        token_embedding_dim=32,
        encoder_channels=16,
        decoder_depth=16,
        transformer_layers=1,
        transformer_heads=2,
        transformer_embed_dim=32,
        transformer_timesteps=4,
        perceptual_weight=0.0,
    ).items():
        setattr(config, key, value)
    return IRISAgent(config, action_size=4, device=torch.device("cpu"))


@pytest.fixture(scope="module")
def checkpoint(tmp_path_factory):
    path = tmp_path_factory.mktemp("iris") / "iris.pt"
    tiny_agent().save(str(path))
    return str(path)


@pytest.fixture
def play(monkeypatch, checkpoint):
    """Run ``run_play`` with scripted keys; return the env, HUD text, dreams."""

    def run(keys, env=None, **kwargs):
        env = env or Env()
        texts, dreamed, pending = [], [], iter([*keys, ord("q")])
        step = play_iris.IRISTokenWorldModel.step

        def spy(self, state, action):
            out = step(self, state, action)
            dreamed.append((state, int(torch.as_tensor(action).item())))
            return out

        monkeypatch.setattr(play_iris.IRISTokenWorldModel, "step", spy)
        monkeypatch.setattr(play_iris, "make_atari_env", lambda *a, **k: env)
        monkeypatch.setattr(cv2, "waitKey", lambda delay: next(pending))
        monkeypatch.setattr(cv2, "putText", lambda img, text, *a: texts.append(text))
        for name in ("namedWindow", "imshow", "destroyAllWindows"):
            monkeypatch.setattr(cv2, name, lambda *a, **k: None)
        play_iris.run_play(checkpoint, device="cpu", **kwargs)
        monkeypatch.setattr(play_iris.IRISTokenWorldModel, "step", step)
        return env, texts, dreamed

    return run


def test_real_mode_steps_the_env_with_the_policy(play):
    env, texts, dreamed = play([NONE] * 3, seed=7)

    assert len(env.actions) == 3
    assert dreamed == []
    assert env.seeds == [7]
    assert env.closed
    assert any(text.startswith("REAL  AGENT  R: 3.0") for text in texts)


def test_keys_name_the_games_own_actions(play):
    # Breakout numbers RIGHT 2 and LEFT 3, unlike the full Atari action set,
    # and has no UP: that key leaves the policy in control.
    env, texts, _ = play([ord("d"), ord("a"), ord(" "), ord("w")])

    assert env.actions[:3] == [2, 3, 1]
    assert 0 <= env.actions[3] < 4
    assert sum("HUMAN" in text for text in texts) == 3


def test_dream_mode_imagines_without_stepping_the_env(play):
    env, texts, dreamed = play([ord("d"), TAB, ord("a"), ord("d")])

    # TAB itself is not an action key, so the policy takes that step.
    assert env.actions == [2]
    assert [action for _, action in dreamed][1:] == [3, 2]
    assert any(text.startswith("DREAM") for text in texts)


def test_dream_starts_from_the_real_frames_and_actions(play):
    _, _, dreamed = play([ord("d"), ord("a"), TAB])

    state, _ = dreamed[0]
    assert state["tokens"].shape == (1, 3, 16)
    assert state["actions"].tolist() == [[2, 3]]


def test_context_is_capped_at_the_models_window(play):
    _, _, dreamed = play([ord("d")] * 9 + [TAB])
    assert dreamed[0][0]["tokens"].shape[1] == 4


def test_finished_episode_resets_and_forgets_its_frames(play):
    env, _, dreamed = play([NONE, NONE, TAB], env=Env(length=2))

    assert env.resets == 2
    assert dreamed[0][0]["tokens"].shape[1] == 1


@pytest.mark.parametrize("control", ["human", "versus"])
def test_human_control_never_uses_the_policy(play, control):
    env, texts, _ = play([NONE, ord("d")], control=control)
    assert env.actions == [0, 2]
    assert any("AGENT: " in text for text in texts) == (control == "versus")


def test_record_writes_real_and_dream_frames(play, tmp_path):
    video = tmp_path / "play.mp4"
    play([NONE, NONE, TAB, NONE], record=str(video))

    cap = cv2.VideoCapture(str(video))
    count = 0
    while cap.read()[0]:
        count += 1
    cap.release()
    assert count == 4


def test_a_game_with_other_actions_is_a_clear_error(play):
    env = Env()
    env.action_space = Discrete(6)
    with pytest.raises(ValueError, match="6 actions.*trained with 4"):
        play([], env=env)


def test_cli_plays_iris(monkeypatch):
    calls = {}
    monkeypatch.setattr(play_iris, "run_play", lambda **kw: calls.update(kw))
    result = CliRunner().invoke(cli.app, ["play", "--model", "iris", "-c", "x.pt"])
    assert result.exit_code == 0, result.output
    assert calls["game"] == "ALE/Pong-v5"
    assert calls["deterministic"] is True


def test_module_cli(monkeypatch):
    calls = {}
    monkeypatch.setattr(play_iris, "run_play", lambda **kw: calls.update(kw))
    monkeypatch.setattr("sys.argv", ["play_iris", "-c", "x.pt", "--versus"])
    play_iris.main()
    assert (calls["control"], calls["game"]) == ("versus", "ALE/Pong-v5")
