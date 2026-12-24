import sys

import numpy as np
import pytest
import torch

pytest.importorskip("gymnasium")
from gymnasium import spaces

from simulusion.envs.vector_env import SimWorker, TorchVectorizedEnv, WorkerError
from simulusion.training.rl_harness import PPOTrainer


import os
import queue as _queue
import time


class CountingImageEnv:
    """Small deterministic image env used by vectorized-env tests."""

    def __init__(self, episode_length=2):
        self.episode_length = episode_length
        self.observation_space = {
            "image": spaces.Box(0, 255, shape=(3, 64, 64), dtype=np.uint8)
        }
        self.action_space = spaces.Discrete(4)
        self.seed_value = 0
        self.step_count = 0
        self.closed = False

    def seed(self, seed):
        self.seed_value = int(seed)

    def _obs(self):
        value = (self.seed_value + self.step_count) % 256
        return {"image": np.full((3, 64, 64), value, dtype=np.uint8)}

    def reset(self):
        self.step_count = 0
        return self._obs()

    def step(self, action):
        self.step_count += 1
        done = self.step_count >= self.episode_length
        info = {"seed": self.seed_value, "step": self.step_count, "action": int(action)}
        return self._obs(), float(self.seed_value + int(action)), done, info

    def render(self):
        return np.full((64, 64, 3), self.seed_value % 256, dtype=np.uint8)

    def close(self):
        self.closed = True


SKIP_SPAWN_ON_WINDOWS = pytest.mark.skipif(
    sys.platform == "win32",
    reason="Spawned workers re-import torch, which outruns the suite timeout.",
)


def make_counting_env():
    return CountingImageEnv()


class FailingStepEnv(CountingImageEnv):
    """Raises on action 3; other actions step normally."""

    def step(self, action):
        if int(action) == 3:
            raise RuntimeError("intentional step failure")
        return super().step(action)


def make_failing_step_env():
    return FailingStepEnv()


class DyingEnv(CountingImageEnv):
    """Takes its whole process down, as a segfaulting simulator does."""

    def step(self, action):
        os._exit(7)


def make_dying_env():
    return DyingEnv()


def run_worker(env_factory, *commands):
    """Run a worker's loop in this process and return everything it reported."""
    command_queue, result_queue = _queue.Queue(), _queue.Queue()
    for command in commands:
        command_queue.put(command)
    command_queue.put(None)
    SimWorker(
        worker_id=3,
        env_factory=env_factory,
        num_envs=1,
        command_queue=command_queue,
        result_queue=result_queue,
        seed=5,
    ).run()
    return [result_queue.get_nowait() for _ in range(result_queue.qsize())]


@pytest.fixture
def vec_env():
    env = TorchVectorizedEnv(
        make_counting_env,
        num_workers=2,
        envs_per_worker=2,
        seed=10,
    )
    try:
        yield env
    finally:
        env.close()


class TestSimWorker:
    def test_reset_and_step_batch_track_each_env_done_independently(self):
        worker = SimWorker(
            worker_id=0,
            env_factory=make_counting_env,
            num_envs=2,
            command_queue=None,
            result_queue=None,
            seed=0,
        )
        worker.envs = [
            CountingImageEnv(episode_length=1),
            CountingImageEnv(episode_length=3),
        ]
        worker.dones = [False, False]
        worker.last_obs = [None, None]

        reset_results = worker._reset_batch()
        assert [result["obs"]["image"][0, 0, 0] for result in reset_results] == [0, 0]
        assert worker.dones == [False, False]

        first_step = worker._step_batch([np.array(1), np.array(2)])
        assert [result["done"] for result in first_step] == [True, False]
        assert [result["reward"] for result in first_step] == [1.0, 2.0]

        second_step = worker._step_batch([np.array(3), np.array(1)])
        assert second_step[0]["obs"] is first_step[0]["obs"]
        assert second_step[0]["reward"] == 0.0
        assert second_step[0]["done"] is True
        assert second_step[0]["info"] == {}
        assert second_step[1]["done"] is False
        assert second_step[1]["info"]["step"] == 2

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_run_assigns_zero_seed_to_first_env(self):
        import multiprocessing as mp

        command_queue = mp.Queue()
        result_queue = mp.Queue()
        worker = SimWorker(
            worker_id=0,
            env_factory=make_counting_env,
            num_envs=2,
            command_queue=command_queue,
            result_queue=result_queue,
            seed=0,
        )
        worker.start()
        try:
            command_queue.put(("reset", None))
            deadline = time.time() + 60.0
            cmd = results = None
            while time.time() < deadline:
                try:
                    cmd, results = result_queue.get(timeout=2.0)
                    break
                except _queue.Empty:
                    continue
            assert cmd is not None, "Worker did not respond within 60 seconds"
            assert cmd == "reset_result"
            seeded_pixels = [int(result["obs"]["image"][0, 0, 0]) for result in results]
            assert seeded_pixels == [0, 1]
        finally:
            command_queue.put(("close", None))
            worker.join(timeout=5.0)
            command_queue.close()
            result_queue.close()
            if worker.is_alive():
                worker.terminate()
                worker.join(timeout=5.0)


class TestTorchVectorizedEnv:
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_reset_batch_returns_normalized_images_in_worker_order(self, vec_env):
        batch = vec_env.reset_batch()

        assert batch["obs"]["image"].shape == (4, 3, 64, 64)
        assert batch["obs"]["image"].dtype == torch.float32
        expected = torch.tensor([10, 11, 12, 13], dtype=torch.float32) / 255.0
        observed = batch["obs"]["image"][:, 0, 0, 0]
        torch.testing.assert_close(observed, expected)

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_step_batch_preserves_batch_shapes_rewards_dones_and_infos(self, vec_env):
        vec_env.reset_batch()
        actions = torch.tensor([0, 1, 2, 3], dtype=torch.long)

        first_step = vec_env.step_batch(actions)
        assert first_step["obs"]["image"].shape == (4, 3, 64, 64)
        assert first_step["reward"].shape == (4,)
        assert first_step["done"].shape == (4,)
        assert len(first_step["info"]) == 4
        torch.testing.assert_close(
            first_step["reward"], torch.tensor([10.0, 12.0, 14.0, 16.0])
        )
        assert first_step["done"].tolist() == [False, False, False, False]
        assert [info["seed"] for info in first_step["info"]] == [10, 11, 12, 13]

        second_step = vec_env.step_batch(actions)
        assert second_step["done"].tolist() == [True, True, True, True]

        third_step = vec_env.step_batch(actions)
        torch.testing.assert_close(third_step["reward"], torch.zeros(4))
        assert third_step["done"].tolist() == [True, True, True, True]
        assert third_step["info"] == [{}, {}, {}, {}]

        reset = vec_env.reset_batch()
        torch.testing.assert_close(
            reset["obs"]["image"][:, 0, 0, 0],
            torch.tensor([10, 11, 12, 13], dtype=torch.float32) / 255.0,
        )

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_render_batch_returns_one_frame_per_env(self, vec_env):
        frames = vec_env.render_batch()

        assert len(frames) == 4
        assert all(frame.shape == (64, 64, 3) for frame in frames)
        assert [int(frame[0, 0, 0]) for frame in frames] == [10, 11, 12, 13]


class TestWorkerErrors:
    def test_worker_reports_an_exception_with_its_traceback(self):
        reset, failure = run_worker(
            make_failing_step_env, ("reset", None), ("step", [3])
        )

        assert reset[0] == "reset_result"
        kind, (command, traceback) = failure
        assert (kind, command) == ("worker_error", "step")
        assert "in step" in traceback
        assert "RuntimeError: intentional step failure" in traceback

    def test_worker_reports_a_failing_env_factory(self):
        def broken_factory():
            raise ImportError("no such simulator")

        [(kind, (command, traceback))] = run_worker(broken_factory, ("reset", None))

        assert (kind, command) == ("worker_error", "init")
        assert "ImportError: no such simulator" in traceback

    def test_worker_rejects_an_unknown_command(self):
        [(kind, (command, traceback))] = run_worker(
            make_counting_env, ("teleport", None)
        )

        assert (kind, command) == ("worker_error", "teleport")
        assert "Unknown worker command" in traceback

    @SKIP_SPAWN_ON_WINDOWS
    def test_error_reaches_the_parent_and_stays_until_close(self):
        env = TorchVectorizedEnv(make_failing_step_env, num_workers=1, seed=5)
        try:
            env.reset_batch()
            with pytest.raises(WorkerError, match="Worker 0 failed during step") as exc:
                env.step_batch(torch.tensor([0, 0, 0, 3]))
            assert "RuntimeError: intentional step failure" in str(exc.value)

            # No restarts were asked for: the next call fails too, at once.
            with pytest.raises(WorkerError, match="intentional step failure"):
                env.reset_batch()
        finally:
            env.close()

    @SKIP_SPAWN_ON_WINDOWS
    def test_restart_recovers_every_worker_with_a_reset(self):
        env = TorchVectorizedEnv(
            make_failing_step_env,
            num_workers=2,
            envs_per_worker=1,
            seed=5,
            max_restarts=1,
        )
        try:
            env.reset_batch()
            with pytest.raises(WorkerError, match="Worker 0 failed"):
                env.step_batch(torch.tensor([3, 0]))

            # Worker 1's answer to the failed step must not be read as the
            # answer to this reset; both envs start again from their own seed.
            reset = env.reset_batch()
            torch.testing.assert_close(
                reset["obs"]["image"][:, 0, 0, 0], torch.tensor([5.0, 6.0]) / 255.0
            )
            step = env.step_batch(torch.tensor([1, 1]))
            assert step["reward"].tolist() == [6.0, 7.0]

            # The one restart is spent.
            with pytest.raises(WorkerError):
                env.step_batch(torch.tensor([3, 0]))
            with pytest.raises(WorkerError):
                env.reset_batch()
        finally:
            env.close()

    @SKIP_SPAWN_ON_WINDOWS
    def test_a_killed_worker_raises_instead_of_hanging_and_restarts(self):
        env = TorchVectorizedEnv(
            make_dying_env, num_workers=1, envs_per_worker=1, seed=5, max_restarts=1
        )
        try:
            env.reset_batch()
            with pytest.raises(WorkerError, match="exited with code 7 during step"):
                env.step_batch(torch.tensor([0]))
            assert env.reset_batch()["obs"]["image"].shape == (1, 3, 64, 64)
        finally:
            env.close()

    def test_negative_max_restarts_is_rejected(self):
        with pytest.raises(ValueError, match="max_restarts"):
            TorchVectorizedEnv(make_counting_env, max_restarts=-1)


class TestPPOTrainerVectorizedHarness:
    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_collect_trajectories_uses_vectorized_reset_and_step_contract(
        self, vec_env
    ):
        torch.manual_seed(0)
        trainer = PPOTrainer(
            vec_env,
            device="cpu",
            num_epochs=1,
            batch_size=4,
        )

        trajectories = trainer.collect_trajectories(num_steps=8)

        assert trajectories["obs"].shape == (2, 4, 3, 64, 64)
        assert trajectories["actions"].shape == (2, 4)
        assert trajectories["log_probs"].shape == (2, 4)
        assert trajectories["rewards"].shape == (2, 4)
        assert trajectories["values"].shape == (2, 4)
        assert trajectories["dones"].shape == (2, 4)
        assert trajectories["dones"][0].tolist() == [False, False, False, False]
        assert trajectories["dones"][1].tolist() == [True, True, True, True]

    @pytest.mark.skipif(
        sys.platform == "win32",
        reason=(
            "Spawned workers re-import torch, which on Windows regularly "
            "outruns the suite timeout. xfail does not help: the worker hangs "
            "rather than fails, and pytest-timeout then kills the whole run."
        ),
    )
    def test_train_step_updates_policy_parameters(self, vec_env):
        torch.manual_seed(0)
        trainer = PPOTrainer(
            vec_env,
            device="cpu",
            num_epochs=1,
            batch_size=4,
        )
        trajectories = trainer.collect_trajectories(num_steps=8)
        before = [
            parameter.detach().clone() for parameter in trainer.policy.parameters()
        ]

        trainer.train_step(trajectories)

        after = list(trainer.policy.parameters())
        assert any(not torch.equal(old, new) for old, new in zip(before, after))
