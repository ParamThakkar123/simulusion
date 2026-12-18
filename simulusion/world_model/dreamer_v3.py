"""DreamerV3 as a :class:`~simulusion.world_model.WorldModel`."""

from __future__ import annotations

from pathlib import Path
from typing import Any, Optional

import torch
import torch.nn.functional as F

from simulusion.world_model.protocol import (
    ActionSpec,
    State,
    Transition,
    WorldModelBase,
    WorldModelSpec,
)


class DreamerV3WorldModel(WorldModelBase):
    """DreamerV3's categorical RSSM with its image decoder, reward and continue heads.

    ``encode`` filters the context through the posterior, starting a new
    episode at the first frame (``is_first``); ``step`` samples the prior, as
    DreamerV3's own imagination does. As in DreamerV3, the reward and continue
    flag of taking an action are predicted at the state it leads to.
    ``terminated`` is the continue probability falling below ``0.5``, which
    :attr:`Transition.info` holds as ``continue_prob``.

    Actions are discrete (indices, one-hot inside) for a model trained with a
    one-hot actor, as on Atari, and continuous in ``[-1, 1]`` otherwise.

    The protocol carries frames only, so the model must encode exactly one
    image and no vector inputs (such as DMC proprioception).

    Args:
        model: A :class:`~simulusion.models.dreamer_v3.DreamerV3` or the
            ``DreamerV3Agent`` wrapping one.
    """

    family = "dreamer-v3"

    def __init__(self, model: Any) -> None:
        dreamer = getattr(model, "dreamer", model)
        for attr in ("rssm", "obs_encoder", "obs_decoder", "continue_model"):
            if not hasattr(dreamer, attr):
                raise TypeError(
                    f"DreamerV3WorldModel needs a DreamerV3 model; "
                    f"{type(model).__name__} has no {attr!r}."
                )
        image_keys = list(dreamer.image_keys)
        if len(image_keys) != 1 or dreamer.vector_keys:
            raise ValueError(
                "DreamerV3WorldModel needs a model that encodes exactly one image "
                f"and no vectors; this one encodes {sorted(dreamer.obs_space)}."
            )
        self.dreamer = dreamer
        self.image_key: str = image_keys[0]
        for module in dreamer.world_model_modules:
            module.eval()
        self.device = torch.device(dreamer.device)
        n = int(dreamer.action_size)
        if dreamer.discrete_actions:
            action = ActionSpec("discrete", n)
        else:
            action = ActionSpec("continuous", n, -1.0, 1.0)
        shape = tuple(int(d) for d in dreamer.obs_space[self.image_key])
        self.spec = WorldModelSpec(
            family=self.family,
            obs_shape=shape,  # type: ignore[arg-type]
            action=action,
            context_frames=1,
            max_context=None,
            has_reward=True,
            has_termination=True,
        )

    def _action_vector(self, action: torch.Tensor) -> torch.Tensor:
        """The ``(B, action_size)`` float vector the RSSM consumes."""
        if self.spec.action.kind == "discrete":
            return F.one_hot(action.long(), self.spec.action.n).float()
        return action.float().clamp(-1.0, 1.0)

    def _encode(self, frames: torch.Tensor, actions: Optional[torch.Tensor]) -> State:
        return self._encode_steps(frames, actions)[-1]

    def _encode_steps(
        self, frames: torch.Tensor, actions: Optional[torch.Tensor]
    ) -> list[State]:
        B, T = frames.shape[:2]
        dreamer = self.dreamer
        state = dreamer.rssm.init_state(B, self.device)
        prev = torch.zeros(B, self.spec.action.n, device=self.device)
        first = torch.ones(B, 1, device=self.device)
        # One pass of the encoder over every frame; frames are already in
        # [0, 1], the range DreamerV3's preprocessing produces.
        embeds = dreamer.obs_encoder({self.image_key: frames.flatten(0, 1)})
        embeds = embeds.reshape(B, T, -1)
        states = []
        for t in range(T):
            if t > 0:
                first = torch.zeros(B, 1, device=self.device)
                if actions is not None:
                    prev = self._action_vector(actions[:, t - 1])
            posterior, _ = dreamer.rssm.observe_step(state, prev, embeds[:, t], first)
            state = dict(posterior)
            states.append(state)
        return states

    def _step(self, state: State, action: torch.Tensor) -> Transition:
        dreamer = self.dreamer
        prior = dict(dreamer.rssm.imagine_step(state, self._action_vector(action)))
        features = dreamer.rssm.get_feat(prior)
        reward = dreamer.reward_model(features).mean.reshape(-1)
        continue_prob = dreamer.continue_model(features).probs.reshape(-1)
        return Transition(
            state=prior,
            reward=reward,
            terminated=continue_prob < 0.5,
            info={"continue_prob": continue_prob},
        )

    def _decode(self, state: State) -> torch.Tensor:
        # The image decoder ends in a sigmoid: already in [0, 1].
        features = self.dreamer.rssm.get_feat(state)
        image: torch.Tensor = self.dreamer.obs_decoder(features)[self.image_key]
        return image

    def _save_weights(self, directory: Path) -> dict[str, str]:
        self.dreamer.save(str(directory / "model.pt"))
        return {"model": "model.pt", "config": "config.yaml"}

    @classmethod
    def _load_weights(
        cls,
        path: Path,
        manifest: Optional[dict[str, Any]],
        device: torch.device,
        options: dict[str, Any],
    ) -> "DreamerV3WorldModel":
        from simulusion.models.dreamer_v3 import DreamerV3

        # DreamerV3.from_pretrained reads checkpoint files, run directories and
        # Hugging Face Hub repos alike.
        return cls(DreamerV3.from_pretrained(path, map_location=device))
