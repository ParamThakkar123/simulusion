<h1 align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/simulusion-logo-dark.svg">
    <img alt="Simulusion" src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/simulusion-logo-light.svg" height="56">
  </picture>
</h1>

<div align="center">
  <p>
    <a href="https://pypi.org/project/simulusion/"><img alt="PyPI version" src="https://badge.fury.io/py/simulusion.svg"></a>
    <a href="https://pypi.org/project/simulusion/"><img alt="PyPI downloads" src="https://img.shields.io/pypi/dm/simulusion.svg"></a>
    <a href="https://opensource.org/licenses/MIT"><img alt="License: MIT" src="https://img.shields.io/badge/License-MIT-yellow.svg"></a>
    <a href="https://www.simulusion.co/docs"><img alt="Documentation" src="https://img.shields.io/badge/docs-link-blue.svg"></a>
    <a href="https://github.com/paramthakkar123/simulusion/actions/workflows/test.yml"><img alt="CI" src="https://github.com/paramthakkar123/simulusion/actions/workflows/test.yml/badge.svg"></a>
  </p>
  <p><strong>Modular PyTorch library for world models — many algorithms, one consistent API.</strong></p>
</div>

> **Formerly TorchWM.** The project was renamed to Simulusion for 1.0 and is
> published on PyPI as `simulusion`: `pip install simulusion`, then `import simulusion`.

**Simulusion brings the major world-model families together under a single PyTorch API.** Train Dreamer, PlaNet, JEPA, IRIS, DIAMOND, DiT, and Genie agents through `create_config` / `create_model` / `make_env`, or drop down to their encoders, decoders, and latent-dynamics backbones to compose your own architecture. Environment adapters (Gym/Gymnasium, DeepMind Control, MuJoCo, Brax, Atari, Unity ML-Agents) and ONNX / TorchScript / TensorRT export come built in.

## See it in action

Every model ships with a demo that trains from scratch on a laptop GPU (RTX
3050, 4 GB) and records what it learned. Most are one-to-two-hour runs, not
paper-scale results: the point is to show what each model does. DreamerV3's
joint-state run follows the paper's protocol for its task.

<table>
<tr>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dreamer"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dreamer_dream.gif" alt="Dreamer" width="100%"></a><br><b>Dreamer</b>: the real environment (left) beside the world model imagining it open loop (right).</td>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#diamond"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/diamond_dream.gif" alt="DIAMOND" width="100%"></a><br><b>DIAMOND</b>: Breakout in the emulator beside a diffusion model generating every frame itself.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dreamerv3"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dreamer_v3_dream.gif" alt="DreamerV3 from pixels" width="100%"></a><br><b>DreamerV3</b> from pixels: its world model tracks the cart and pole through 45 imagined steps.</td>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dreamerv3"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dreamer_v3_proprio_policy.gif" alt="DreamerV3 from joint states" width="100%"></a><br><b>DreamerV3</b> from joint states, trained with the paper's protocol: swing-up return 866 of about 880.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dreamerv3"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dreamer_v3_boxing_dream.gif" alt="DreamerV3 imagining Boxing" width="100%"></a><br><b>DreamerV3</b> on Atari100k Boxing: the real game beside the world model imagining it from the policy's actions.</td>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dreamerv3"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dreamer_v3_boxing_policy.gif" alt="DreamerV3 playing Boxing" width="100%"></a><br><b>DreamerV3</b> playing a full round of Boxing after 400K frames: it wins by 84 points (the published paper reports 82).</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#genie"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/genie_replay.gif" alt="Genie" width="100%"></a><br><b>Genie</b>: a real Sonic clip beside Genie regenerating it from the first frame, with actions it learned from unlabelled video.</td>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#iris"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/iris_dream.gif" alt="IRIS" width="100%"></a><br><b>IRIS</b>: a policy boxing inside a Transformer world model made of discrete tokens.</td>
</tr>
<tr>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#planet"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/planet_dream.gif" alt="PlaNet" width="100%"></a><br><b>PlaNet</b>: a latent model predicting the future while a CEM planner searches inside it.</td>
<td width="50%" valign="top"><a href="https://www.simulusion.co/docs/gallery#dit"><img src="https://raw.githubusercontent.com/ParamThakkar123/simulusion/main/docs/source/_static/gallery/dit_samples.png" alt="DiT" width="100%"></a><br><b>DiT</b>: CIFAR-10 samples from a class-conditional Diffusion Transformer, one row per class.</td>
</tr>
</table>

More clips, learning curves and the commands to reproduce each one are in the
[gallery](https://www.simulusion.co/docs/gallery); the scripts live in [`demos/`](demos/).
The trained Dreamer, DreamerV2, PlaNet, IRIS, DiT and I-JEPA checkpoints are on
the Hugging Face Hub in the
[Simulusion demo models](https://huggingface.co/collections/simillusion/simulusion-demo-models-6ae0419992e0177bc1695362)
collection; each model card shows how to load it.

## Quick Start

```bash
# Install the core package from PyPI.
# This keeps environment integrations and experiment logging optional.
pip install simulusion

# With extras
pip install simulusion[gym]       # Gym/Gymnasium environments (runnable quick start)
pip install simulusion[dmc]       # DeepMind Control Suite (walker-walk, cheetah-run, ...)
                               # On CPython 3.13 also run: python -m simulusion.install_dmc
pip install simulusion[worldmodels] # Classic World Models (ConvVAE + CMA-ES controller)
pip install simulusion[ml-agents] # Unity ML-Agents
pip install simulusion[ml]        # TensorBoard, W&B logging
pip install simulusion[viz]       # Latent-space visualization (plotly, UMAP)
pip install simulusion[dev]       # Testing and linting

# Or add it to a uv-managed project.
uv add simulusion
```

Simulusion depends on PyTorch but does not force a single PyTorch wheel index. If you need a specific PyTorch build, install or add the PyTorch packages with the index recommended for your platform by the [PyTorch installation selector](https://pytorch.org/get-started/locally/):

```bash
# Example: CUDA 12.1 wheels. Choose a different index for CPU, ROCm, CUDA 11.x, CUDA 12.4+, or macOS.
uv add torch torchvision torchaudio --index https://download.pytorch.org/whl/cu121
```

Use the friendly top-level API for the common path. The example below runs on a
base `pip install simulusion[gym]` — no simulator downloads required:

```python
import simulusion

# Trains a Dreamer agent on a Gymnasium task. Bump `total_steps` for real runs.
# `seed_steps` of random play come first and count towards `total_steps`; the
# final checkpoint is written to `<logdir>/ckpts/` when training finishes.
agent = simulusion.create_model(
    "dreamer",
    env="Pendulum-v1",
    env_backend="gym",
    seed_steps=1_000,
    total_steps=10_000,
)
agent.train()
```

To train on DeepMind Control tasks such as `walker-walk`, install the DMC extra
(`pip install simulusion[dmc]`) and use the default backend:

```python
agent = simulusion.create_model("dreamer", env="walker-walk", total_steps=1_000_000)
agent.train()
```

### Swap the algorithm, keep the code

Every algorithm in the table below is reachable through the same factory, so
comparing them is a loop rather than a rewrite:

```python
import simulusion

for algo in ["dreamer-v1", "dreamer-v2"]:
    agent = simulusion.create_model(
        algo, env="Pendulum-v1", env_backend="gym", total_steps=20_000
    )
    agent.train()
```

`examples/algorithm_comparison.py` runs exactly this and writes a comparison
plot.

### One trainer, one config file

Every family also trains on one shared `Trainer` from a YAML run config.
Device, precision, resuming, evaluation and checkpoints work the same for all
of them, and every run
writes its resolved `config.yaml` and `run.json` (git commit, package
versions) so it can be repeated:

```bash
simulusion train --config dreamer model.env=cheetah-run trainer.precision=bf16
simulusion train --config iris game=ALE/Breakout-v5
simulusion train genie data.path=data/clips trainer.max_steps=20000
simulusion train --config runs/<a previous run>/config.yaml     # repeat it
```

World models also train **without their agent**, from recorded episodes,
including robot data converted from LeRobot, and any
agent that speaks the `WorldModel` protocol can then plan with them:

```bash
simulusion datasets import lerobot datasets/pusht data/pusht
simulusion train --config dreamer-wm data.path=data/pusht
```

See the [trainer guide](https://www.simulusion.co/docs/trainer-guide)
and the [data guide](https://www.simulusion.co/docs/episodes-and-datasets).

### Watch it train

Record environments, replay them and train these models on the
[Simulusion Platform](https://www.simulusion.co). Runs show up on its dashboard:

```bash
export PLATFORM_URL=https://platform.simulusion.co PLATFORM_TOKEN=spt_...   # a token from its Team page
simulusion train --config dreamer-wm data.path=data/pusht   # reported as it trains
simulusion sync runs/my_offline_run                         # or sent afterwards
```

Live metrics, run comparison with the settings runs differ in, logs, and what
the world model **imagines next to what really happened**. At every evaluation
the trainer shows the model the start of a few real clips, replays their
actions and records the rest of the dream, with its PSNR against simply
repeating the last frame. Training runs started from the platform are
reported without setting anything. Imagined rollouts are recorded for every
`WorldModel` family; DreamerV3 runs show metrics, config and logs only.

## Features

- Unified interfaces across world-model algorithms: one `WorldModel` protocol,
  one `Trainer`, one YAML run config per experiment
- One episode format for video, RL and robot data, with a LeRobot reader
- DreamerV3 with fixed hyperparameters across domains, and 12M-400M model-size presets
- Modular encoders, decoders, dynamics models, and backbones
- Training and inference utilities for model-based reinforcement learning
- Environment integrations for Gym/Gymnasium, Unity ML-Agents, MuJoCo, Brax, and robotics extras
- Optional logging, visualization, development, and documentation extras

## Architecture

```mermaid
flowchart LR
    subgraph API["simulusion API"]
        CFG["create_config()"]
        MDL["create_model()"]
        ENV["make_env()"]
    end

    subgraph CONFIGS["Configs"]
        DC["DreamerConfig / DreamerV3Config"]
        JC["JEPAConfig"]
        IC["IRISConfig"]
        GC["GenieConfig"]
        DIC["DiTConfig / DiamondConfig"]
    end

    subgraph AGENTS["Agents / Models"]
        DR["Dreamer / DreamerV1 / DreamerV2 / DreamerV3"]
        JP["JEPAAgent"]
        IR["IRISAgent"]
        GN["Genie"]
        DT["DiT / DIAMOND"]
    end

    subgraph BACKBONES["Backbones"]
        RSSM["RSSM / CategoricalRSSM / ModularRSSM"]
        VIT["VisionTransformer"]
        VQ["VQ-VAE / VideoTokenizer"]
        ST["STTransformer"]
        DIF["DDPM / DiT diffusion"]
    end

    subgraph ENVS["Environments"]
        GYM["Gym / Atari"]
        DMC["DeepMind Control"]
        MJ["MuJoCo"]
        BR["Brax"]
        UN["Unity ML-Agents"]
        ROB["Robotics"]
        more["..."]
    end

    subgraph EXPORT["Export"]
        ONNX["ONNX"]
        TS["TorchScript"]
        TRT["TensorRT"]
    end

    CFG --> CONFIGS
    MDL --> AGENTS
    ENV --> ENVS
    AGENTS --> BACKBONES
    AGENTS -.-> ENVS
    AGENTS --> EXPORT
```

## Supported Algorithms

Every row is a registry entry — pass the name straight to `simulusion.create_model(...)`
or `simulusion.create_config(...)`. Run `simulusion.list_models()` for the live list.

Each **Open in Colab** button opens a notebook in [`notebooks/`](notebooks/) that trains
the algorithm from scratch on a free Colab GPU in about half an hour and shows what it
learned. Rows that share a notebook (`dreamer` and `dreamer-v1`; the three Genie sizes)
are the same model.

**Train this in the platform**, on recordings of your own environment and on your
own GPUs: [Dreamer](https://platform.simulusion.co/training/new/?family=dreamer-wm&utm_source=library&utm_medium=readme) ·
[IRIS](https://platform.simulusion.co/training/new/?family=iris-wm&utm_source=library&utm_medium=readme) ·
[DIAMOND](https://platform.simulusion.co/training/new/?family=diamond-wm&utm_source=library&utm_medium=readme) ·
[Genie](https://platform.simulusion.co/training/new/?family=genie&utm_source=library&utm_medium=readme) ·
[World Models VAE](https://platform.simulusion.co/training/new/?family=vae&utm_source=library&utm_medium=readme)

| Name | Algorithm | Description | Key Features | Try it |
|------|-----------|-------------|--------------|--------|
| `dreamer` | **Dreamer** | Model-based RL with latent dynamics (alias for `dreamer-v1`) | Imagination, actor-critic | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/dreamer.ipynb) |
| `dreamer-v1` | **DreamerV1** | Latent imagination with Gaussian heads | Normal heads, standard KL | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/dreamer.ipynb) |
| `dreamer-v2` | **DreamerV2** | Discrete latents for pixel control | Symlog two-hot heads, balanced KL | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/dreamer_v2.ipynb) |
| `dreamer-v3` | **DreamerV3** | One configuration across domains, pixels or state | Categorical latents with free bits, percentile return normalization, LaProp | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/dreamer_v3.ipynb) |
| `planet` | **PlaNet** | Latent planning from pixels, no explicit policy | RSSM, CEM planner | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/planet.ipynb) |
| `modular-rssm` | **ModularRSSM** | Composable recurrent state-space model | Swappable priors/posteriors, custom heads | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/modular_rssm.ipynb) |
| `iris` | **IRIS** | Sample-efficient RL with Transformers | Discrete VAEs, world models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/iris.ipynb) |
| `jepa` | **JEPA** | Self-supervised visual representations | Masked prediction, ViT | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/jepa.ipynb) |
| `lewm` | **LeWorldModel** | JEPA world model trained end to end from pixels, planned to goal images | SIGReg anti-collapse, AdaLN action conditioning, CEM goal planning | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/lewm.ipynb) |
| `dit` | **DiT** | Diffusion Transformer workflows | Patch embeddings, diffusion backbones | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/dit.ipynb) |
| `diamond` | **DIAMOND** | Diffusion world model for pixel-control RL | EDM sampling, Atari imagination rollouts | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/diamond.ipynb) |
| `genie` | **Genie** | Generative interactive environments from video | Latent actions, spatiotemporal transformer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/genie.ipynb) |
| `genie-small` | **Genie (small)** | Development- and test-sized Genie | Same architecture, reduced width/depth | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/genie.ipynb) |
| `genie-large` | **Genie (large)** | Scaled-up Genie variant | Higher capacity dynamics + tokenizer | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/ParamThakkar123/simulusion/blob/main/notebooks/genie.ipynb) |

## Documentation

- [Full Documentation](https://www.simulusion.co/docs)
- [Installation Guide](https://www.simulusion.co/docs/installation)
- [Training Guide](https://www.simulusion.co/docs/training)
- [API Reference](https://www.simulusion.co/docs/api-reference)

## Community

- [Issue Tracker](https://github.com/paramthakkar123/simulusion/issues)
- [Discussions](https://github.com/paramthakkar123/simulusion/discussions)
- [PyPI](https://pypi.org/project/simulusion/)
- [Contributing Guide](CONTRIBUTING.md)
- [Code of Conduct](CODE_OF_CONDUCT.md)

> Simulusion follows [semantic versioning](https://semver.org/) as of 1.0.0. The
> public API — everything listed in the [Public API reference](https://www.simulusion.co/docs/public-api)
> and re-exported from the top-level `simulusion` namespace — will not break within
> the 1.x line; anything removed gets a deprecation warning for at least one
> minor release first. Submodule internals not listed there may still change.
