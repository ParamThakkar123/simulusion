# Gallery

What every model in Simulusion looks like in action. Each clip below was produced by
the scripts in [`demos/`](https://github.com/ParamThakkar123/simulusion/tree/main/demos),
trained from scratch on a single **laptop GPU (RTX 3050, 4 GB)**, most of them for
one to two hours. They show what the library does in a short budget, not the
paper results, which need far more compute. The exception is
{ref}`DreamerV3 <gallery-dreamer-v3>`, whose proprioceptive run follows the
paper's protocol for its task. Every section ends with the commands that
reproduce it, and most of the trained models can be
{ref}`downloaded <gallery-pretrained-checkpoints>` instead.

Record environments, replay them and train these models on the
[Simulusion Platform](https://www.simulusion.co).

```{raw} html
<div class="demo-grid">
  <a class="demo-card" href="#gallery-dreamer">
    <video src="_static/gallery/dreamer_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">Dreamer</span><span class="demo-card-text">Learns a world model from pixels and trains its policy inside it.</span></span>
  </a>
  <a class="demo-card" href="#gallery-dreamer-v3">
    <video src="_static/gallery/dreamer_v3_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">DreamerV3</span><span class="demo-card-text">One fixed configuration across domains, from pixels or joint states.</span></span>
  </a>
  <a class="demo-card" href="#gallery-planet">
    <video src="_static/gallery/planet_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">PlaNet</span><span class="demo-card-text">Plans every action by searching inside its learned latent model.</span></span>
  </a>
  <a class="demo-card" href="#gallery-diamond">
    <video src="_static/gallery/diamond_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">DIAMOND</span><span class="demo-card-text">A diffusion model that generates the next Atari frame.</span></span>
  </a>
  <a class="demo-card" href="#gallery-iris">
    <video src="_static/gallery/iris_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">IRIS</span><span class="demo-card-text">A Transformer that imagines Atari as sequences of discrete tokens.</span></span>
  </a>
  <a class="demo-card" href="#gallery-genie">
    <video src="_static/gallery/genie_replay.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">Genie</span><span class="demo-card-text">A playable world model learned from unlabelled gameplay video.</span></span>
  </a>
  <a class="demo-card" href="#gallery-dit">
    <video src="_static/gallery/dit_denoising.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">DiT</span><span class="demo-card-text">A class-conditional Diffusion Transformer denoising CIFAR-10.</span></span>
  </a>
  <a class="demo-card" href="#gallery-modular-rssm">
    <video src="_static/gallery/modular_rssm_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <span class="demo-card-body"><span class="demo-card-title">ModularRSSM</span><span class="demo-card-text">Swap a world model's backbone and compare the predictions.</span></span>
  </a>
  <a class="demo-card" href="#gallery-i-jepa">
    <img src="_static/gallery/jepa_neighbours.png" alt="I-JEPA nearest neighbours" loading="lazy">
    <span class="demo-card-body"><span class="demo-card-title">I-JEPA</span><span class="demo-card-text">Self-supervised image features, learned without pixels or labels.</span></span>
  </a>
</div>
```

## How to read the world-model clips

Most clips put the **real environment on the left** and the **world model on the
right**. The model is shown a few real frames ("observed"), then its
observations are cut off and it predicts every later frame on its own
("imagined t+k"), given the same actions the agent takes in the real
environment. Nothing on the right is copied from the left: wherever the two
halves drift apart is exactly where the model is wrong.

---

(gallery-dreamer)=
## Dreamer

Dreamer learns a recurrent state-space model of the environment from pixels,
then trains an actor-critic purely on imagined trajectories. Here it is on the
DeepMind Control *cartpole swing-up* task. In 60k environment steps (about
95 minutes) its evaluation return rose from about 75 to 493, out of a maximum of
roughly 880: the policy swings the pole up but cannot yet balance it. The world
model tracks the real cart for about ten imagined steps before it drifts.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/dreamer_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Left: the real environment. Right: Dreamer's world model, given 5 real frames and then imagining the next 45 open loop from the policy's actions.</figcaption>
</figure>
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/dreamer_policy.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The policy, trained only in imagination, swinging the pole up in the real environment.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/dreamer_curve.png" alt="Dreamer evaluation return over training" loading="lazy">
    <figcaption>Evaluation return over training.</figcaption>
  </figure>
</div>
```

```bash
python demos/dreamer_demo.py train --env cartpole-swingup --steps 60000
python demos/dreamer_demo.py record
```

**DreamerV2** swaps in symlog two-hot reward and value heads and a balanced KL.
On the same budget its return rose from about 75 to between 165 and 250. It
trained at batch 32 rather than 50, the most that fit beside MuJoCo's renderer
on a 4 GB GPU. Train it with `create_model("dreamer-v2")`, or:

```{raw} html
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/dreamer_v2_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>DreamerV2 on the same task: real environment and open-loop imagination.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/dreamer_v2_curve.png" alt="DreamerV2 evaluation return over training" loading="lazy">
    <figcaption>DreamerV2 evaluation return over training.</figcaption>
  </figure>
</div>
```

```bash
python demos/dreamer_demo.py train --algo dreamer-v2 --batch-size 32 --run demos/runs/dreamer_v2
python demos/dreamer_demo.py record --run demos/runs/dreamer_v2
```

See {doc}`dreamer` for the method and the full API.

---

(gallery-dreamer-v3)=
## DreamerV3

DreamerV3 trains with one set of hyperparameters across domains, and its
benchmark presets set each benchmark's protocol from Table 2 of the paper (step
budget, action repeat, replay ratio and model size). Both runs below use the
12M model on *cartpole swing-up*, the same task as Dreamer above, whose
maximum return is roughly 880.

**From joint states (Proprio Control).** The paper's protocol: 500k
environment steps, action repeat 2, replay ratio 512. Evaluation return passed
840 by 60k steps and held between 857 and 866 from 210k steps to the end; the
final evaluation scored 866 and the recorded episode 865. Training took about
13 hours.

```{raw} html
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/dreamer_v3_proprio_policy.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The policy, trained on joint positions and velocities, swinging the pole up and balancing it.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/dreamer_v3_proprio_curve.png" alt="DreamerV3 proprio evaluation return over training" loading="lazy">
    <figcaption>Evaluation return over 500k environment steps.</figcaption>
  </figure>
</div>
```

**From pixels (Visual Control).** 300k of the protocol's 1M environment steps,
at replay ratio 128 instead of 512, to fit the run into about 5 hours.
Evaluation return climbed from 21 to between 740 and 840 over the last
50k steps. The world model, given 5 real frames, keeps tracking the cart and
pole through all 45 imagined steps of the clip.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/dreamer_v3_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Left: the real environment. Right: DreamerV3's world model, given 5 real frames and then imagining the next 45 open loop from the policy's actions.</figcaption>
</figure>
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/dreamer_v3_policy.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The pixel-based policy in the real environment.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/dreamer_v3_curve.png" alt="DreamerV3 visual evaluation return over training" loading="lazy">
    <figcaption>Evaluation return over 300k environment steps.</figcaption>
  </figure>
</div>
```

Each run is a single seed on a single task, so neither is a benchmark score.
The proprio run was interrupted by the machine running out of memory and
resumed from its checkpoints four times; checkpoints keep the weights and
optimizers but not the replay buffer, so each resume refilled replay from
fresh experience. The evaluation return did not drop across the restarts.

```bash
python demos/dreamer_v3_demo.py train --benchmark dmc-proprio --task cartpole-swingup \
    --steps 500000 --run demos/runs/dreamer_v3_proprio
python demos/dreamer_v3_demo.py record --run demos/runs/dreamer_v3_proprio

python demos/dreamer_v3_demo.py train --benchmark dmc-visual --task cartpole-swingup \
    --steps 300000 --replay-ratio 128 --run demos/runs/dreamer_v3
python demos/dreamer_v3_demo.py record --run demos/runs/dreamer_v3
```

Add `--resume` to continue an interrupted run. See {doc}`dreamer_v3` for the
method, the presets and the full API.

---

(gallery-planet)=
## PlaNet

PlaNet has no policy network. At every step it searches over action sequences
with the cross-entropy method *inside* its learned latent model and executes the
first action of the best plan. Same task as Dreamer, so the two are comparable:
in 75 minutes its evaluation return rose from 76 to 435, and the recorded
planner episode below scores 388.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/planet_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Left: the real environment. Right: PlaNet's latent model predicting open loop from the planner's actions.</figcaption>
</figure>
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/planet_policy.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The CEM planner controlling the real environment.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/planet_curve.png" alt="PlaNet evaluation return over training" loading="lazy">
    <figcaption>Evaluation return over training.</figcaption>
  </figure>
</div>
```

```bash
python demos/planet_demo.py train --minutes 75
python demos/planet_demo.py record
```

See {doc}`planet`.

---

(gallery-diamond)=
## DIAMOND

DIAMOND's world model is a diffusion model: it generates each next Atari frame
by denoising, conditioned on the previous four frames and the action. The agent
is trained entirely on frames the model generates. After 21 epochs (about
1.75 hours) the model renders Breakout's walls, bricks, score and paddle
convincingly, but it has not yet learned the ball, which is one or two pixels at
64x64; small, fast objects are the last thing it picks up. The agent, trained on
those frames, is correspondingly weak.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/diamond_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Left: Breakout in the emulator. Right: the diffusion model, started from the same four frames and fed the same actions, generating every later frame from its own previous outputs.</figcaption>
</figure>
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/diamond_play_in_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The agent playing entirely inside the world model; no emulator is involved.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/diamond_curve.png" alt="DIAMOND denoising loss over training" loading="lazy">
    <figcaption>Denoising loss over training.</figcaption>
  </figure>
</div>
```

```bash
python demos/diamond_demo.py train --epochs 21
python demos/diamond_demo.py record
```

To drive the model yourself with the keyboard, run
`simulusion play --model diamond -c demos/runs/diamond/checkpoint_20.pt --game Breakout-v5`
and press `TAB` to switch between the real game and the dream. See {doc}`diamond`.

---

(gallery-iris)=
## IRIS

IRIS compresses every frame into 16 discrete tokens with a VQ autoencoder,
then models the game as a sequence of tokens and actions with a Transformer. The
policy learns from Transformer imagination only.

Trained on Atari Boxing for 300 epochs (60,000 real environment steps, in stages
on the 4 GB laptop GPU), the world model keeps the ring, both boxers and the
scoreboard through 16 tokens per frame, and the policy has learned to close in
and trade punches. In a full two-minute round in the real emulator it led 29-21
with 24 seconds left and lost 31-32: level with the game's built-in opponent,
not yet better. The paper reaches about +70 with several times more policy
training per epoch.

```{raw} html
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/iris_tokens.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>Each real Boxing frame (left) and its reconstruction from 16 tokens (right): the only view of the game the world model gets.</figcaption>
  </figure>
  <figure class="demo-media">
    <video src="_static/gallery/iris_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The policy acting inside the Transformer's imagination, starting from one real frame.</figcaption>
  </figure>
</div>
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/iris_policy.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>The policy (the white boxer) playing a full round of real Boxing from tokenized frames; the label is its running score.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/iris_curve.png" alt="IRIS losses over training" loading="lazy">
    <figcaption>Autoencoder reconstruction loss and the Transformer's next-token loss over training.</figcaption>
  </figure>
</div>
```

```bash
python demos/iris_demo.py train --game ALE/Boxing-v5 --run demos/runs/iris_boxing --until-epoch 300 \
    --autoencoder-steps 200 --transformer-steps 200 --actor-critic-steps 50 --actor-critic-batch 64
python demos/iris_demo.py record --run demos/runs/iris_boxing --policy-steps 2000
```

The demo keeps the paper's architecture and its schedule (autoencoder alone
until epoch 25, the policy from epoch 50). To fit a 4 GB GPU the policy takes
50 updates per epoch instead of 200, because each one imagines 20 frames token
by token. `--resume` continues an interrupted run and `--until-epoch` makes it
stop at the same epoch however often it was restarted. See {doc}`iris`.

---

(gallery-genie)=
## Genie

Genie learns from gameplay video alone, with no actions recorded. A latent
action model discovers a small vocabulary of "controls" from how consecutive
frames differ, and a MaskGIT dynamics model generates the next frame given one.
Trained here for 6,000 steps (about 1.5 hours) on Sonic from the TinyWorlds
dataset.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/genie_replay.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Left: a real clip. Right: Genie's generation from only its first frame, driven by the latent actions it inferred from the real clip.</figcaption>
</figure>
<figure class="demo-media">
  <video src="_static/gallery/genie_tokens.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Real frames and their reconstruction from Genie's video tokens.</figcaption>
</figure>
```

At this budget Genie reproduces the scene layout, but the scene stays largely
still, and its 8 latent actions are not yet distinct controls: played from the
same frame, they produce nearly the same video. Learning separable actions is
the part of Genie that needs the most training. Frames are sampled at
temperature 0.3 (`record --temperature`).

```bash
python demos/genie_demo.py train --steps 6000
python demos/genie_demo.py record
```

See {doc}`genie`.

---

(gallery-dit)=
## DiT

A Diffusion Transformer (DiT-S/4, 33M parameters) trained class-conditionally
on CIFAR-10 for 40 epochs, about two hours, and sampled with classifier-free
guidance at scale 4.

```{raw} html
<div class="demo-pair">
  <figure class="demo-media">
    <video src="_static/gallery/dit_denoising.mp4" autoplay loop muted playsinline preload="metadata"></video>
    <figcaption>Denoising from pure Gaussian noise over 1000 DDPM steps; one row per class.</figcaption>
  </figure>
  <figure class="demo-media">
    <img src="_static/gallery/dit_samples.png" alt="DiT samples, one row per CIFAR-10 class" loading="lazy">
    <figcaption>Final samples, one row per CIFAR-10 class.</figcaption>
  </figure>
</div>
```

```bash
python demos/dit_demo.py train --epochs 40 --batch-size 64
python demos/dit_demo.py record
```

See {doc}`dit`.

---

(gallery-modular-rssm)=
## ModularRSSM

`ModularRSSM` builds a world model from interchangeable parts: an encoder, a
decoder and a recurrent backbone. The demo trains the same encoder and decoder
with a GRU and with an LSTM backbone on identical data, then lets both predict
the future.

```{raw} html
<figure class="demo-media">
  <video src="_static/gallery/modular_rssm_dream.mp4" autoplay loop muted playsinline preload="metadata"></video>
  <figcaption>Real frames, then the GRU and LSTM world models predicting open loop from the same actions.</figcaption>
</figure>
<figure class="demo-media">
  <img src="_static/gallery/modular_rssm_curve.png" alt="Reconstruction error for both backbones" loading="lazy">
  <figcaption>Reconstruction error (half the summed squared error per frame) for both backbones, 25 minutes each.</figcaption>
</figure>
```

```bash
python demos/modular_rssm_demo.py train --minutes-per-backbone 25
python demos/modular_rssm_demo.py record
```

See {doc}`modular_rssm_guide`.

---

(gallery-i-jepa)=
## I-JEPA

I-JEPA learns image features without reconstructing pixels and without labels:
it predicts the *representations* of masked image blocks from a visible context
block. A ViT-Tiny trained for 30 epochs on CIFAR-10 (about an hour) shows
what that buys: classifying test images by their 20 nearest training images in
feature space scores 41.1%, against 29.6% for the same network at random
initialisation (chance is 10%).

```{raw} html
<figure class="demo-media">
  <img src="_static/gallery/jepa_neighbours.png" alt="Test images and their nearest training images in I-JEPA feature space" loading="lazy">
  <figcaption>Each row: a test image (left) and its nearest training images in the encoder's feature space. No labels were used to train the encoder or to find the neighbours.</figcaption>
</figure>
```

```bash
python demos/jepa_demo.py train --epochs 30
python demos/jepa_demo.py record
```

See {doc}`jepa`.

---

(gallery-pretrained-checkpoints)=
## Pretrained checkpoints

The checkpoints behind these clips are on the Hugging Face Hub, in the
[Simulusion demo models](https://huggingface.co/collections/simillusion/simulusion-demo-models-6ae0419992e0177bc1695362)
collection. Each model card links the paper, repeats the results above and
shows how to load the model.

| Model | Trained on | Hub repo |
|---|---|---|
| Dreamer | DMC cartpole swing-up | [`simillusion/dreamer-dmc-cartpole-swingup`](https://huggingface.co/simillusion/dreamer-dmc-cartpole-swingup) |
| DreamerV2 | DMC cartpole swing-up | [`simillusion/dreamerv2-dmc-cartpole-swingup`](https://huggingface.co/simillusion/dreamerv2-dmc-cartpole-swingup) |
| PlaNet | DMC cartpole swing-up | [`simillusion/planet-dmc-cartpole-swingup`](https://huggingface.co/simillusion/planet-dmc-cartpole-swingup) |
| IRIS | Atari Boxing | [`simillusion/iris-atari-boxing`](https://huggingface.co/simillusion/iris-atari-boxing) |
| DiT | CIFAR-10 | [`simillusion/dit-s4-cifar10`](https://huggingface.co/simillusion/dit-s4-cifar10) |
| I-JEPA | CIFAR-10 | [`simillusion/ijepa-vit-tiny-cifar10`](https://huggingface.co/simillusion/ijepa-vit-tiny-cifar10) |

The world models load through the common interface:

```python
from huggingface_hub import snapshot_download
from simulusion.world_model import load_world_model

wm = load_world_model(snapshot_download("simillusion/iris-atari-boxing"), "iris")
```

DIAMOND, Genie and ModularRSSM are not published yet: the DIAMOND and Genie
runs above are too short to be useful as checkpoints.

---

## Reproduce everything

```bash
python demos/run_all.py            # trains and records every demo, about thirteen hours on a 4 GB laptop GPU
python demos/build_gallery.py      # copies the media into docs/source/_static/gallery
```

Each demo runs on its own, one after another: several hold gigabytes of replay
data in RAM and most of a 4 GB GPU. See
[`demos/README.md`](https://github.com/ParamThakkar123/simulusion/blob/main/demos/README.md)
for details and per-demo options.
