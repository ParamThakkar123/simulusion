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
    """The categorical RSSM of a DreamerV3 agent, with its decoder and heads.

    ``encode`` filters the context through the posterior and ``step`` samples
    the prior, as DreamerV3's own acting and imagination do. Actions are
    discrete for agents with a one-hot actor and continuous in ``[-1, 1]``
    otherwise. ``terminated`` is the predicted continue probability falling
    below ``0.5``; the probability itself is in ``info["continue_prob"]``.

    Args:
        model: A :class:`~simulusion.models.dreamer_v3.DreamerV3` or the
            ``DreamerV3Agent`` wrapping one. It must encode exactly one image:
            the protocol's observations are frames, so models that also (or
            only) read vectors cannot be wrapped.
    """

    family = "dreamer-v3"

    def __init__(self, model: Any) -> None:
        dreamer = getattr(model, "dreamer", model)
        if len(dreamer.image_keys) != 1 or dreamer.vector_keys:
            raise TypeError(
                "The WorldModel protocol observes one image; this DreamerV3 "
                f"encodes {sorted(dreamer.obs_space)}."
            )
        self.dreamer = dreamer
        self.image_key = dreamer.image_keys[0]
        for module in dreamer.world_model_modules:
            module.eval()
        self.device = torch.device(dreamer.device)
        n = int(dreamer.action_size)
        c, h, w = (int(d) for d in dreamer.obs_space[self.image_key])
        self.spec = WorldModelSpec(
            family=self.family,
            obs_shape=(c, h, w),
            action=(
                ActionSpec("discrete", n)
                if dreamer.discrete_actions
                else ActionSpec("continuous", n, -1.0, 1.0)
            ),
            context_frames=1,
            max_context=None,
            has_reward=True,
            has_termination=True,
        )

    def _action_vector(self, action: torch.Tensor) -> torch.Tensor:
        """The vector the RSSM was trained on: 0/1 one-hot, or clipped floats."""
        if self.spec.action.kind == "discrete":
            return F.one_hot(action, self.spec.action.n).float()
        return action.clamp(-1.0, 1.0)

    def _encode(self, frames: torch.Tensor, actions: Optional[torch.Tensor]) -> State:
        B, T = frames.shape[:2]
        rssm = self.dreamer.rssm
        embed = self.dreamer.obs_encoder({self.image_key: frames})
        state = rssm.init_state(B, self.device)
        # Nothing was done before the first frame: a zero vector, not action 0.
        none = torch.zeros(B, self.spec.action.n, device=self.device)
        for t in range(T):
            prev = none
            if t > 0 and actions is not None:
                prev = self._action_vector(actions[:, t - 1])
            state, _ = rssm.observe_step(state, prev, embed[:, t])
        return dict(state)

    def _step(self, state: State, action: torch.Tensor) -> Transition:
        dreamer = self.dreamer
        prior = dreamer.rssm.imagine_step(state, self._action_vector(action))
        features = dreamer.rssm.get_feat(prior)
        continue_prob = dreamer.continue_model(features).probs
        return Transition(
            state=dict(prior),
            reward=dreamer.reward_model(features).mean,
            terminated=continue_prob < 0.5,
            info={"continue_prob": continue_prob},
        )

    def _decode(self, state: State) -> torch.Tensor:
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

        return cls(DreamerV3.from_pretrained(path, map_location=device))
