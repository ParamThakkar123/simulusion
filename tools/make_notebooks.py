"""Write notebooks/<key>.ipynb: one Colab quick start per algorithm in the README.

Each notebook clones the repository, installs it with the extras it needs,
runs the algorithm's demo script (demos/) at a Colab-sized budget, and shows
the clips and images the demo records. Edit the specs here, then regenerate:

    python tools/make_notebooks.py
"""

from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

REPO = "ParamThakkar123/simulusion"
GALLERY = "https://paramthakkar123.github.io/simulusion/gallery.html"
DOCS = "https://paramthakkar123.github.io/simulusion"
# The Simulusion Platform's new-training form; ?family=<run config> picks the
# model. Only the run configs the platform offers: dreamer-wm, iris-wm,
# diamond-wm, genie, vae (tests/test_platform_links.py checks every link).
PLATFORM_TRAIN = "https://platform.simulusion.co/training/new/?family="
# Says where the click came from (the README and examples use their own medium).
PLATFORM_TAG = "&utm_source=library&utm_medium=notebook"


def md(text: str) -> dict:
    return {"cell_type": "markdown", "metadata": {}, "source": _lines(text)}


def code(text: str) -> dict:
    return {
        "cell_type": "code",
        "execution_count": None,
        "metadata": {},
        "outputs": [],
        "source": _lines(text),
    }


def _lines(text: str) -> list[str]:
    text = text.strip("\n")
    lines = text.split("\n")
    return [line + "\n" for line in lines[:-1]] + [lines[-1]]


SHOW = '''from pathlib import Path
from IPython.display import Image, Video, Markdown, display


def show(run):
    """Display every clip and image a demo recorded into <run>/media."""
    media = Path(run) / "media"
    for path in sorted(media.glob("*.mp4")) + sorted(media.glob("*.png")):
        display(Markdown(f"**{path.name}**"))
        if path.suffix == ".mp4":
            display(Video(str(path), embed=True, html_attributes="controls loop autoplay muted"))
        else:
            display(Image(str(path)))'''


def notebook(spec: dict) -> dict:
    key = spec["key"]
    badge = (
        f"[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)]"
        f"(https://colab.research.google.com/github/{REPO}/blob/main/notebooks/{key}.ipynb)"
    )
    gallery = f"{GALLERY}#{spec['gallery']}" if spec.get("gallery") else GALLERY
    paper = f"[{spec['paper'][0]}]({spec['paper'][1]})" if spec.get("paper") else None
    intro = f"# {spec['title']}\n\n{badge}\n\n{spec['intro']}\n"
    if paper:
        intro += f"\n**Paper:** {paper}\n"
    intro += (
        f"\nThis notebook trains {spec['name']} from scratch with "
        f"[Simulusion](https://github.com/{REPO}) at a budget that fits a free "
        f"Colab GPU ({spec['minutes']}), then shows what it learned. "
        "Results at this budget are a first look, not paper numbers"
        + (
            f": the [gallery]({gallery}) shows the full-budget run.\n\n"
            if spec.get("gallery")
            else ".\n\n"
        )
        + "**Before you start:** *Runtime → Change runtime type → T4 GPU*."
    )

    extras = ",".join(spec["extras"])
    setup = (
        "!nvidia-smi -L || echo 'No GPU found: Runtime -> Change runtime type -> T4 GPU'\n"
        f"!git clone -q --depth 1 https://github.com/{REPO}.git\n"
        "%cd simulusion\n"
        f'!pip install -q -e ".[{extras}]" imageio matplotlib'
    )
    if spec.get("mujoco"):
        setup = "%env MUJOCO_GL=egl\n" + setup

    cells = [
        md(intro),
        md(
            "## Setup\n\nClones the repository (for the `demos/` scripts) and installs Simulusion"
            f" with the `{extras}` extras. Takes a minute or two."
        ),
        code(setup),
        code(SHOW),
    ]
    if spec.get("api"):
        cells += [md(spec["api"][0]), code(spec["api"][1])]
    for text, source in spec.get("data", []) + spec.get("before_train", []):
        cells += [md(text), code(source)]
    cells += [
        md(f"## Train\n\n{spec['train_md']}"),
        code(spec["train"]),
        md(f"## See what it learned\n\n{spec['record_md']}"),
        code(spec["record"]),
        code(f"show({spec['run']!r})"),
        md(spec.get("next", _next(spec, gallery))),
    ]
    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "colab": {"provenance": [], "gpuType": "T4"},
            "kernelspec": {"display_name": "Python 3", "name": "python3"},
            "language_info": {"name": "python"},
        },
        "nbformat": 4,
        "nbformat_minor": 0,
    }


def _next(spec: dict, gallery: str) -> str:
    text = "## Next steps\n\n"
    text += f"- **Full budget:** `{spec['full']}` ({spec['full_note']}).\n"
    if spec.get("pretrained"):
        text += (
            f"- **Pretrained:** the {spec['name']} checkpoint from the gallery is on the "
            "Hugging Face Hub; see "
            f"[pretrained checkpoints]({GALLERY}#gallery-pretrained-checkpoints).\n"
        )
    if spec.get("gallery"):
        text += f"- **Gallery:** [{spec['name']} at full budget]({gallery}).\n"
    if spec.get("guide"):
        text += (
            f"- **Guide:** [{spec['name']} documentation]({DOCS}/{spec['guide']}).\n"
        )
    if spec.get("platform"):
        text += (
            f"- **Your own environment:** [train {spec['name']} in the Simulusion "
            f"Platform]({PLATFORM_TRAIN}{spec['platform']}{PLATFORM_TAG}), on recordings of it "
            "and on your own GPUs.\n"
        )
    return text


LEWM_EVAL = '''import numpy as np
import torch
from simulusion.agents.planning import GoalCEMPlanner, GoalPlanningAgent
from simulusion.benchmarks.goal_reaching import RandomGoalAgent, run_goal_reaching
from simulusion.envs.two_room import TwoRoomEnv
from simulusion.utils.utils import Mp4Writer
from simulusion.world_model import load_world_model

device = "cuda" if torch.cuda.is_available() else "cpu"
wm = load_world_model("runs/lewm/world_model", device=device)
env = TwoRoomEnv(size=64, max_episode_steps=None, seed=0)


class Recorder:
    """Passes through to an agent and keeps every frame it sees, beside the goal."""

    def __init__(self, agent):
        self.agent, self.trials = agent, []

    def reset(self, goal):
        self.goal = goal["image"]
        self.trials.append([])
        self.agent.reset(goal)

    def act(self, obs):
        self.trials[-1].append(np.concatenate([obs["image"], self.goal], axis=2))
        return self.agent.act(obs)


planner = GoalCEMPlanner(horizon=5, candidates=300, iterations=30, elites=30)
lewm = Recorder(GoalPlanningAgent(wm, planner=planner, frameskip=5))
result = run_goal_reaching("two_room", lewm, "data/two_room_eval", trials=20, env=env)
random = run_goal_reaching("two_room", RandomGoalAgent(env.action_space, seed=0),
                           "data/two_room_eval", trials=20, env=env)
print(f"LeWM success rate:   {result.success_rate:.0%}")
print(f"random success rate: {random.success_rate:.0%}")

Path("runs/lewm/media").mkdir(parents=True, exist_ok=True)
# Agent (left) and goal (right), 4x upscaled; Mp4Writer takes BGR frames.
clip = [np.repeat(np.repeat(f.transpose(1, 2, 0), 4, 0), 4, 1)[..., ::-1]
        for frames in lewm.trials[:4] for f in frames]
with Mp4Writer("runs/lewm/media/reach.mp4", fps=15, size=clip[0].shape[1::-1]) as video:
    for frame in clip:
        video.write(frame)'''


CIFAR = (
    "## Data\n\nDownloads CIFAR-10 (170 MB) into `data/`.",
    "!python -c \"import torchvision; torchvision.datasets.CIFAR10('data', download=True)\"",
)


def dreamer_spec(
    key: str, algo: str, name: str, title: str, paper, intro: str, api: str
) -> dict:
    return dict(
        key=key,
        name=name,
        title=title,
        paper=paper,
        intro=intro,
        gallery="gallery-dreamer",
        guide="dreamer.html",
        platform="dreamer-wm",
        pretrained=True,
        extras=["gym", "dmc", "viz"],
        mujoco=True,
        minutes="about 25 minutes",
        api=(
            "## The model\n\nEvery algorithm is a registry entry. `create_config` returns "
            "its defaults, and `create_model` builds it from the same name plus overrides.",
            api,
        ),
        train_md=(
            f"Trains {name} on DeepMind Control cartpole swing-up from 64×64 pixels for "
            "20k environment steps (the gallery run uses 60k). It collects "
            "random play first, then alternates world-model, actor and critic updates."
        ),
        train=f"!python demos/dreamer_demo.py train --algo {algo} --steps 20000 --run runs/{key}",
        record_md=(
            "`dream.mp4` puts the real environment (left) beside the world model "
            "imagining it open loop from the same actions (right); `policy.mp4` is "
            "the trained policy; `curve.png` is the learning curve."
        ),
        record=f"!python demos/dreamer_demo.py record --run runs/{key}",
        run=f"runs/{key}",
        full=f"python demos/dreamer_demo.py train --algo {algo}",
        full_note="60k environment steps, one to two hours on a T4",
    )


SPECS = [
    dreamer_spec(
        "dreamer",
        "dreamer",
        "Dreamer",
        "Dreamer (DreamerV1)",
        (
            "Dream to Control: Learning Behaviors by Latent Imagination (Hafner et al., 2020)",
            "https://arxiv.org/abs/1912.01603",
        ),
        "Dreamer learns a latent world model (an RSSM) from pixels and trains an "
        "actor-critic purely on trajectories imagined inside it. In Simulusion `dreamer` "
        "is an alias for `dreamer-v1`.",
        'import simulusion\n\ncfg = simulusion.create_config("dreamer")\n'
        'print({k: getattr(cfg, k) for k in ("env", "env_backend", "action_repeat", '
        '"stoch_size", "deter_size", "imagine_horizon")})',
    ),
    dreamer_spec(
        "dreamer_v2",
        "dreamer-v2",
        "DreamerV2",
        "DreamerV2",
        (
            "Mastering Atari with Discrete World Models (Hafner et al., 2021)",
            "https://arxiv.org/abs/2010.02193",
        ),
        "DreamerV2 replaces Dreamer's Gaussian latents with discrete categorical ones, "
        "trains reward and value heads with symlog two-hot targets, and balances the KL "
        "between prior and posterior.",
        'import simulusion\n\ncfg = simulusion.create_config("dreamer-v2")\n'
        'print({k: getattr(cfg, k) for k in ("env", "env_backend", "action_repeat", '
        '"stoch_size", "deter_size", "imagine_horizon")})',
    ),
    dict(
        key="dreamer_v3",
        name="DreamerV3",
        title="DreamerV3",
        paper=(
            "Mastering Diverse Domains through World Models (Hafner et al., 2023)",
            "https://arxiv.org/abs/2301.04104",
        ),
        intro=(
            "DreamerV3 runs one fixed configuration across domains: categorical latents "
            "with free bits, symexp two-hot reward and critic heads, percentile return "
            "normalization and the LaProp optimizer with adaptive gradient clipping."
        ),
        gallery="gallery-dreamer-v3",
        guide="dreamer_v3.html",
        pretrained=False,
        extras=["gym", "dmc", "viz"],
        mujoco=True,
        minutes="about 30 minutes",
        api=(
            "## The model\n\nEach benchmark has a preset (model size and replay ratio) from "
            "the paper. `benchmark_config` returns it as a `DreamerV3Config`.",
            "from simulusion.configs.dreamer_v3_benchmarks import benchmark_config\n\n"
            'cfg = benchmark_config("dmc-visual", "cartpole-swingup")\n'
            'print({k: getattr(cfg, k) for k in ("env", "model_size", "replay_ratio", '
            '"latent_dim", "imagine_horizon")})',
        ),
        train_md=(
            "Trains DreamerV3 on DeepMind Control cartpole swing-up from pixels for 20k "
            "environment frames, with the replay ratio lowered from the paper's 512 to "
            "64 so it fits the session (the gallery run uses 300k frames at ratio 128)."
        ),
        train=(
            "!python demos/dreamer_v3_demo.py train --benchmark dmc-visual "
            "--steps 20000 --replay-ratio 64 --eval-every 10000 --run runs/dreamer_v3"
        ),
        record_md=(
            "`dream.mp4` is the real environment beside the world model imagining it "
            "from the policy's actions; `policy.mp4` is the policy; `curve.png` is "
            "the evaluation return."
        ),
        record="!python demos/dreamer_v3_demo.py record --run runs/dreamer_v3",
        run="runs/dreamer_v3",
        full="python demos/dreamer_v3_demo.py train --benchmark dmc-visual",
        full_note="300k frames at replay ratio 128, about five hours",
    ),
    dict(
        key="planet",
        name="PlaNet",
        title="PlaNet",
        paper=(
            "Learning Latent Dynamics for Planning from Pixels (Hafner et al., 2019)",
            "https://arxiv.org/abs/1811.04551",
        ),
        intro=(
            "PlaNet learns a recurrent state-space model (RSSM) from pixels and has no "
            "policy network: at every step a cross-entropy-method (CEM) planner searches "
            "action sequences inside the model and executes the first action."
        ),
        gallery="gallery-planet",
        guide="planet.html",
        pretrained=True,
        extras=["gym", "dmc", "viz"],
        mujoco=True,
        minutes="about 20 minutes",
        train_md=(
            "Trains PlaNet on DeepMind Control cartpole swing-up for 20 minutes of "
            "wall-clock time (the gallery run uses 75). Each epoch runs model updates, "
            "then one episode of exploration with the planner."
        ),
        train="!python demos/planet_demo.py train --minutes 20 --run runs/planet",
        record_md=(
            "`dream.mp4` is the real environment beside the model's open-loop "
            "prediction; `policy.mp4` is the CEM planner acting; `curve.png` is the "
            "episode return."
        ),
        record="!python demos/planet_demo.py record --run runs/planet",
        run="runs/planet",
        full="python demos/planet_demo.py train",
        full_note="75 minutes",
    ),
    dict(
        key="modular_rssm",
        name="ModularRSSM",
        title="ModularRSSM",
        intro=(
            "ModularRSSM is a recurrent state-space model built from swappable parts: "
            "the recurrent backbone, prior, posterior and heads are all arguments. This "
            "notebook trains the same model with a GRU and with an LSTM backbone on the "
            "same data and compares their predictions."
        ),
        gallery="gallery-modular-rssm",
        guide="modular_rssm_guide.html",
        pretrained=False,
        extras=["gym", "dmc", "viz"],
        mujoco=True,
        minutes="about 20 minutes",
        api=(
            '## The model\n\n`create_model("modular-rssm", ...)` builds the model from '
            "its parts; `backbone_type` picks the recurrent cell.",
            "import simulusion\n\n"
            'for backbone in ("gru", "lstm"):\n'
            '    model = simulusion.create_model("modular-rssm", action_size=1, backbone_type=backbone)\n'
            '    print(backbone, sum(p.numel() for p in model.parameters()), "parameters")',
        ),
        train_md=(
            "Collects 30 episodes of random play on cartpole swing-up, then trains a "
            "GRU and an LSTM ModularRSSM on them for 8 minutes each (the gallery run "
            "uses 60 episodes and 30 minutes)."
        ),
        train=(
            "!python demos/modular_rssm_demo.py train --episodes 30 "
            "--minutes-per-backbone 8 --run runs/modular_rssm"
        ),
        record_md=(
            "`dream.mp4` shows a held-out episode beside the GRU's and the LSTM's "
            "open-loop predictions; `curve.png` compares their losses."
        ),
        record="!python demos/modular_rssm_demo.py record --run runs/modular_rssm",
        run="runs/modular_rssm",
        full="python demos/modular_rssm_demo.py train",
        full_note="60 episodes, 30 minutes per backbone",
    ),
    dict(
        key="iris",
        name="IRIS",
        title="IRIS",
        paper=(
            "Transformers are Sample-Efficient World Models (Micheli et al., 2023)",
            "https://arxiv.org/abs/2209.00588",
        ),
        intro=(
            "IRIS compresses Atari frames into discrete tokens with a VQ autoencoder, "
            "models the game as a sequence of those tokens with a GPT-style Transformer, "
            "and trains its policy entirely inside that Transformer."
        ),
        gallery="gallery-iris",
        guide="iris.html",
        platform="iris-wm",
        pretrained=True,
        extras=["gym", "viz"],
        minutes="about 30 minutes",
        api=(
            "## The model\n\n`IRISConfig`'s defaults are the paper's (ICLR 2023, Appendix A).",
            'import simulusion\n\ncfg = simulusion.create_config("iris")\nprint(cfg)',
        ),
        train_md=(
            "Trains IRIS on Atari Boxing for 25 minutes. The paper's schedule is 600 "
            "epochs, which takes days, so after this budget the autoencoder already "
            "reconstructs frames but the policy is still close to random."
        ),
        train="!python demos/iris_demo.py train --game ALE/Boxing-v5 --minutes 25 --run runs/iris",
        record_md=(
            "`tokens.mp4` is the game beside its reconstruction from discrete tokens; "
            "`dream.mp4` is the policy acting inside the Transformer world model; "
            "`policy.mp4` is the policy in the real game; `curve.png` is the return."
        ),
        record="!python demos/iris_demo.py record --run runs/iris",
        run="runs/iris",
        full="python demos/iris_demo.py train --game ALE/Boxing-v5 --resume",
        full_note="run it repeatedly with `--resume` until epoch 300 or more; multi-day",
    ),
    dict(
        key="jepa",
        name="I-JEPA",
        title="I-JEPA",
        paper=(
            "Self-Supervised Learning from Images with a Joint-Embedding Predictive "
            "Architecture (Assran et al., 2023)",
            "https://arxiv.org/abs/2301.08243",
        ),
        intro=(
            "I-JEPA learns image representations without labels or pixel reconstruction: "
            "a predictor sees some patches of an image and predicts the *embeddings* of "
            "masked target blocks produced by a slowly moving target encoder."
        ),
        gallery="gallery-i-jepa",
        guide="jepa.html",
        pretrained=True,
        extras=["viz"],
        minutes="about 20 minutes",
        api=(
            "## The model\n\n",
            'import simulusion\n\ncfg = simulusion.create_config("jepa")\nprint(cfg)',
        ),
        data=[CIFAR],
        train_md=(
            "Trains a small ViT with I-JEPA on CIFAR-10 for 5 epochs (the gallery run "
            "uses 30). No labels are used."
        ),
        train="!python demos/jepa_demo.py train --epochs 5 --workers 2 --run runs/jepa",
        record_md=(
            "`neighbours.png` shows test images and their nearest training images in "
            "embedding space; `patches.png` colours each patch by the top principal "
            "components of its features. The kNN accuracy on labels the model never "
            "saw is printed and saved in `knn.json`."
        ),
        record="!python demos/jepa_demo.py record --run runs/jepa --bank 10000 --queries 2000",
        run="runs/jepa",
        full="python demos/jepa_demo.py train",
        full_note="30 epochs",
    ),
    dict(
        key="dit",
        name="DiT",
        title="DiT (Diffusion Transformer)",
        paper=(
            "Scalable Diffusion Models with Transformers (Peebles and Xie, 2023)",
            "https://arxiv.org/abs/2212.09748",
        ),
        intro=(
            "A Diffusion Transformer denoises images patch by patch with a ViT conditioned "
            "on the timestep and the class through adaptive layer norm. In Simulusion DiT "
            "is a component: world models such as DIAMOND-style video models build on it."
        ),
        gallery="gallery-dit",
        guide="dit.html",
        pretrained=True,
        extras=["viz"],
        minutes="about 25 minutes",
        api=(
            "## The model\n\n",
            'import simulusion\n\ncfg = simulusion.create_config("dit")\nprint(cfg)',
        ),
        data=[CIFAR],
        before_train=[
            (
                "## Sample from the trained model\n\nThe DiT behind the gallery (40 epochs) is on "
                "the Hugging Face Hub as "
                "[`simillusion/dit-s4-cifar10`](https://huggingface.co/simillusion/dit-s4-cifar10). "
                "This downloads it and samples one row per class with classifier-free guidance, "
                "in about a minute.",
                "from huggingface_hub import snapshot_download\n\n"
                'snapshot_download("simillusion/dit-s4-cifar10", local_dir="runs/dit_pretrained")\n'
                "!python demos/dit_demo.py record --run runs/dit_pretrained\n"
                'show("runs/dit_pretrained")',
            )
        ],
        train_md=(
            "Trains a class-conditional DiT on CIFAR-10 for 2 epochs, about 20 minutes (the gallery run "
            "uses 40). Diffusion models need tens of epochs: after "
            "two, the samples are still mostly noise. Compare them with the pretrained "
            "model's above to see how far training has to go."
        ),
        train="!python demos/dit_demo.py train --epochs 2 --run runs/dit",
        record_md=(
            "`samples.png` has one row per CIFAR-10 class, sampled with classifier-free "
            "guidance; `denoising.mp4` shows the reverse diffusion from noise."
        ),
        record="!python demos/dit_demo.py record --run runs/dit",
        run="runs/dit",
        full="python demos/dit_demo.py train",
        full_note="40 epochs",
    ),
    dict(
        key="diamond",
        name="DIAMOND",
        title="DIAMOND",
        paper=(
            "Diffusion for World Modeling: Visual Details Matter in Atari "
            "(Alonso et al., 2024)",
            "https://arxiv.org/abs/2405.12399",
        ),
        intro=(
            "DIAMOND's world model is a diffusion model: it generates each next Atari "
            "frame from the previous frames and the action with EDM sampling, and an "
            "actor-critic is trained entirely in those generated frames."
        ),
        gallery="gallery-diamond",
        guide="diamond.html",
        platform="diamond-wm",
        pretrained=False,
        extras=["gym", "viz"],
        minutes="about 30 minutes",
        api=(
            "## The model\n\n",
            'import simulusion\n\ncfg = simulusion.create_config("diamond")\nprint(cfg)',
        ),
        train_md=(
            "Trains DIAMOND on Atari Breakout for 5 epochs of collection, diffusion, "
            "reward and actor-critic updates (the gallery run uses 21)."
        ),
        train="!python demos/diamond_demo.py train --epochs 5 --run runs/diamond",
        record_md=(
            "`dream.mp4` is the emulator beside the diffusion model generating the "
            "frames itself from the same actions; `play_in_dream.mp4` is the agent "
            "playing with no emulator at all; `curve.png` is the learning curve."
        ),
        record="!python demos/diamond_demo.py record --run runs/diamond",
        run="runs/diamond",
        full="python demos/diamond_demo.py train",
        full_note="21 epochs",
    ),
    dict(
        key="lewm",
        name="LeWorldModel",
        title="LeWorldModel (LeWM)",
        paper=(
            "LeWorldModel: Stable End-to-End Joint-Embedding Predictive Architecture "
            "from Pixels (Maes et al., 2026)",
            "https://arxiv.org/abs/2603.19312",
        ),
        intro=(
            "LeWorldModel is a JEPA world model trained end to end from pixels. A ViT "
            "encodes each frame, a causal transformer predicts the next frame's "
            "embedding from the actions, and the SIGReg term keeps the embeddings from "
            "collapsing, with no reward, reconstruction or target encoder. It acts by "
            "planning toward a goal image with CEM in embedding space."
        ),
        pretrained=False,
        extras=["viz"],
        minutes="about 20 minutes",
        api=(
            "## The model\n\n`LeWMConfig`'s defaults are the paper's (224-pixel frames, "
            "ViT-Tiny). This notebook uses 64-pixel frames, the Two-Room environment's "
            "native size, with 8-pixel patches.",
            'import simulusion\n\ncfg = simulusion.create_config("lewm")\nprint(cfg)',
        ),
        data=[
            (
                "## Data\n\nLeWM learns offline, from reward-free episodes. This collects them in "
                "Two-Room, a point agent that has to pass through a door to reach the other "
                "room. 400 training episodes come from the environment's default policy, one "
                "trip through the door each. The 20 held-out episodes keep crossing for all "
                "200 steps, so every one is long enough for a goal 100 steps ahead.",
                "from simulusion.data.collect import collect_goal_episodes\n"
                "from simulusion.envs.goal_policies import DoorSeeker\n\n"
                'collect_goal_episodes("two_room", "data/two_room", episodes=400, length=200,\n'
                '                      env_kwargs={"size": 64}, seed=0)\n'
                'collect_goal_episodes("two_room", "data/two_room_eval", episodes=20, length=200,\n'
                '                      env_kwargs={"size": 64}, seed=100_000,\n'
                "                      policy=DoorSeeker(single_trip=False, seed=1))",
            )
        ],
        train_md=(
            "Trains LeWM on the episodes with the shared trainer for 5 epochs. The "
            "trained world model is written to `runs/lewm/world_model`."
        ),
        train=(
            "!simulusion train lewm data.path=data/two_room model.img_size=64 "
            "model.patch_size=8 model.epochs=5 trainer.precision=auto "
            "trainer.run_name=lewm trainer.log_every=50"
        ),
        record_md=(
            "Goal reaching, the paper's protocol for Two-Room: start in a logged state, "
            "reach the state 100 steps later in the same episode within 150 steps. "
            "LeWM plans with CEM toward the goal frame's embedding; a random agent on the "
            "same trials is the floor. At this budget expect LeWM a little above the "
            "random agent (a test run: 30% against 20%); more data and epochs widen the "
            "gap. `reach.mp4` shows a few trials, the agent beside its goal."
        ),
        record=LEWM_EVAL,
        run="runs/lewm",
        full=(
            "simulusion train lewm data.path=data/two_room model.img_size=224 "
            "model.epochs=10"
        ),
        full_note="the paper's 224-pixel frames and schedule",
    ),
    dict(
        key="genie",
        name="Genie",
        title="Genie",
        paper=(
            "Genie: Generative Interactive Environments (Bruce et al., 2024)",
            "https://arxiv.org/abs/2402.15391",
        ),
        intro=(
            "Genie learns a playable world model from video alone. A video tokenizer "
            "turns frames into discrete tokens, a latent action model discovers a small "
            "vocabulary of actions from how consecutive frames differ, and a dynamics "
            "transformer predicts the next frame's tokens given one of those actions. "
            "The registry also has `genie-small` and `genie-large` presets of the same "
            "architecture."
        ),
        gallery="gallery-genie",
        guide="genie.html",
        platform="genie",
        pretrained=False,
        extras=["genie", "viz"],
        minutes="about 25 minutes",
        api=(
            "## The model\n\n"
            "Genie has three parts: the video tokenizer, the latent action model and "
            "the dynamics model. The registry has the same architecture at three "
            "sizes. This builds each one on PyTorch's `meta` device, which creates "
            "the parameters' shapes without allocating memory, so even `genie-large` "
            "(billions of parameters, too big for a Colab GPU) can be counted. The "
            "demo below trains a smaller model still, sized for a free GPU.",
            "import torch\n"
            "import simulusion\n\n"
            "def millions(module):\n"
            "    return sum(p.numel() for p in module.parameters()) / 1e6\n\n"
            "print(f\"{'preset':12s} {'tokenizer':>10s} {'actions':>10s} {'dynamics':>10s} {'total':>10s}\")\n"
            'with torch.device("meta"):\n'
            '    for name in ("genie-small", "genie", "genie-large"):\n'
            "        model = simulusion.create_model(name)\n"
            "        parts = [millions(model.video_tokenizer), millions(model.latent_action_model),\n"
            "                 millions(model.dynamics_model), millions(model)]\n"
            '        print(f"{name:12s}" + "".join(f"{m:>10,.1f}M" for m in parts))',
        ),
        train_md=(
            "Trains Genie on Sonic gameplay clips from the TinyWorlds dataset (about "
            "250 MB, downloaded from the Hugging Face Hub on first use) for 1,000 steps "
            "(the gallery run uses 6,000)."
        ),
        train="!python demos/genie_demo.py train --steps 1000 --run runs/genie",
        record_md=(
            "`tokens.mp4` is a real clip beside its reconstruction from video tokens; "
            "`replay.mp4` is Genie regenerating a clip from its first frame with the "
            "latent actions it inferred; `actions.mp4` shows one frame rolled forward "
            "under each latent action; `curve.png` is the loss."
        ),
        record="!python demos/genie_demo.py record --run runs/genie",
        run="runs/genie",
        full="python demos/genie_demo.py train",
        full_note="6,000 steps",
    ),
]


def main(out: str) -> None:
    out_dir = Path(out)
    out_dir.mkdir(parents=True, exist_ok=True)
    for spec in SPECS:
        path = out_dir / f"{spec['key']}.ipynb"
        path.write_text(
            json.dumps(notebook(spec), indent=1, ensure_ascii=False) + "\n",
            encoding="utf-8",
            newline="\n",
        )
        print("wrote", path)
    # CI runs `ruff format --check .`, which includes notebooks.
    try:
        subprocess.run(["ruff", "format", str(out_dir)], check=True)
    except FileNotFoundError:
        print("ruff not found: run `ruff format notebooks` before committing")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "notebooks")
