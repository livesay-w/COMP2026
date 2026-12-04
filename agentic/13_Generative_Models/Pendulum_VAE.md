# Pendulum VAE: learning a pendulum's state from pictures

Week 13 agentic session (Generative Models). Chosen 2026-12-04 from the options in `Generative_Models_Ideas.md`.

**Goal (since 2026-12-04):** from only 8 training images of a pendulum, generate the image at any input angle θ,
including angles never seen in training (see the redirected plan below).

*Original goal (steps 1–2):* train a VAE on images of a pendulum, without telling it θ, and check whether its latent
space recovers the angle as a loop.

**Units:** natural units, rod length ℓ = 1, g = 1, m = 1, so ω₀ = √(g/ℓ) = 1. θ is measured from the downward vertical,
counter-clockwise positive: the bob sits at (sin θ, −cos θ) with y pointing up.

**Interpreter:** miniconda base (`C:\Users\wrl62\miniconda3\python.exe`: numpy, matplotlib, torch 2.14 CPU).

---

## Plan (redirected 2026-12-04)

**New end goal:** train on only **8 images** (θ = 0°, 45°, …, 315°) and get a model that generates the image for **any
input angle θ**, including the angles it was not trained on. This is conditional generation, p(image | θ). With one image
per angle nothing is random, so in practice the model is a conditional decoder (a conditional VAE's latent would
switch off).

The trap: halfway between training angles, a model can cross-fade its two neighbours, giving two half-bright ghost
pendulums. The centroid angle of step 1 is fooled by that (the average of two ghosts points about the right way), so
step 3 adds a ghost metric and proves that each metric catches the cheat it is meant to catch.

| # | What | Consistency check |
|---|---|---|
| 1 | `pendulum.py`: render images at any θ (done) | θ from the brightness centroid matches; mirror symmetry; 2π periodicity |
| 2 | VAE on 10k single frames, d = 1, 2, 3 (first pass, kept as background) | See step 2 below: the d = 2 loop is closed but tangled |
| 3 | Data, metrics, baselines (done): 8 training angles, 3600 unseen test angles; baselines *nearest training image* and *linear cross-fade* of the two neighbours | Each baseline is caught: nearest-neighbour by the angle error (up to 22.5°), cross-fade by the ghost metric (bob peak halves, two blobs) |
| 4 | Model A (done: 13%, a smoothed cross-fade): conditional decoder, MLP (cos θ, sin θ) → 1024 pixels | At unseen angles: angle error, one bob at distance 1 from the pivot, pixel error vs the true image; does it beat cross-fade? |
| 5 | Model B (B2 done: 100%; B1 73–88% but unconverged, validity checks fail): coordinate network f(x, y, cos θ, sin θ) → one pixel's brightness (weights shared across pixels) | Same metrics. Prediction: B generalises far better than A, because it can represent rotation while A can only blend |
| 6 | Goal demo: GIF sweeping θ through 0–360°, true vs generated; optionally the number of training angles needed (4, 8, 16) | Goal met if, at unseen angles, the image has one bob at distance 1, at the right angle within a few degrees, and beats cross-fade on pixel error |

Superseded (the original plan): β-VAE scan, generation from the latent, VAE on frame pairs (phase portrait), double pendulum.

---

## Step 1 — `pendulum.py`: rendering (done)

Images are 32 × 32, spanning [−1.25, 1.25]² in units of ℓ, with y up (row 0 is the top). Rod: Gaussian profile across
the segment from the pivot to the bob, peak 0.5. Bob: Gaussian blob, peak 1. The pixel value is the maximum of the two.
The images are smooth, with no hard edges, which suits a VAE's Gaussian/Bernoulli decoder.
`dataset(n, seed)` draws θ uniformly from [0, 2π) and renders n images (10k in under a second), so no data files are
stored: every script regenerates its data from a seed.

Check (`check_step1.py`; miniconda base, seconds): all pass.
1. θ read back from the brightness centroid vs true θ, 3600 angles: max error **0.077°**. The error has a 4-fold
   ripple, as the square pixel grid should produce.
2. Mirror symmetry, image(−θ) = image(θ) flipped left–right: exact (difference 0).
3. Periodicity, image(θ + 2π) = image(θ): exact.
4. Brightest pixel vs the bob's true position (sin θ, −cos θ): within 0.055, less than one pixel (0.081).
5. `dataset` is reproducible from its seed.

Figure: `figures/step_1_images.png` (8 samples around the circle; read-back error vs θ).

## Step 2 — `vae.py`, `step2.py`: VAE on single frames (first pass; check [3] **fails**)

Setup: fully connected VAE 1024 → 256 → 64 → d (mirrored decoder), BCE reconstruction + KL, Adam 1e-3, batch 128,
200 epochs, 10k training images (seed 0) and 2k held out (seed 1); d = 1, 2, 3, about 90 s each (`runs/step2.log`).

Check (`check_step2.py` → `runs/check_step2.log`):

| | d = 1 | d = 2 | d = 3 |
|---|---|---|---|
| [4] held-out vs training reconstruction | 0.0% gap | 0.0% | 0.1% |
| [1] reconstructed-angle error, median / 95th pct | 1.90° / 3.61° | 0.28° / 0.98° | (all < 10°) |
| angles with error > 10° (of 3600) | 16 | 7 | 0 |
| KL per latent dimension (nats) | 4.37 | 2.47, 2.43 | 2.48, **0.30**, 2.12 |
| [3] winding of μ(θ) around its centre | | **0** (fails) | |

What the latent curves look like (diagnostic plot, not saved):
- **d = 1:** the line holds the circle by cutting it into three arcs (jumps at θ ≈ 12°, 90°, 230°). The 16 bad
  reconstructions sit at the jumps. This is the expected failure of a 1D latent.
- **d = 2:** μ(θ) is a closed, continuous curve, but a contorted one. It wiggles to fill the prior's disc instead of
  forming a simple circle, and it crosses itself near the centre. So the winding number around its centre is 0, and
  the 7 bad reconstructions are at the crossing, where two different angles get nearby latent codes.
- **d = 3:** no failures. One dimension is partly switched off (KL 0.30, posterior σ 0.79), but not fully (the
  pre-set threshold was 0.1).

Why: with the standard ELBO (β = 1) it pays to make the latent curve long relative to the posterior width
(σ ≈ 0.11), because a longer curve means more distinguishable angles and sharper reconstructions. A long curve inside
the N(0, 1) disc has to wiggle. The check's expectation, a simple loop around the centre, was too naive for β = 1.

## Step 3 — `task.py`: the task, metrics and cheating baselines (done)

Rules that keep it honest (enforced by the structure of `task.py`):
- A model gets `train_set()` (8 images, θ = 0°, 45°, …, 315°) and nothing else. It is judged as a function
  θ → image by `evaluate(generate, θ)`, which renders the true images itself and never hands them to the model.
- Test angles are (k + ½) · 0.1°, k = 0 … 3599: none is a training angle (closest 0.05° away).
- Tuning in steps 4–5 uses `val_angles()` (360 random angles, seed 2), never the test grid.

Metrics. The pivot is at the origin, so a real bob sits on the unit circle; the brightness profile around that circle
(bilinear between pixels) gives:
- **angle error**: brightness-weighted mean angle within ±20° of the profile's maximum, vs θ. The bare argmax was
  biased up to 3° on true images by the interpolation, and the step-1 **centroid is fooled by a cross-fade** (the
  average of two ghosts points between them), so neither is used.
- **bob peak**: the profile's maximum, ≈ 1 for one real bob at distance 1, ≈ 0.5 for two half-bright ghosts.
- **blobs**: number of arcs of the circle above 0.25; 1 for a real pendulum.
- **pixel MSE** vs the true image.
- **pass** = angle error < 2° and bob peak > 0.8 and exactly 1 blob.

Check (`check_step3.py` → `runs/check_step3.log`; miniconda base, seconds): all pass.
0. No test or validation angle is a training angle; both baselines reproduce the 8 training images exactly.
1. Truth passes at all 3600 test angles (angle error ≤ 0.45°, bob peak ≥ 0.93).
2. Nearest-neighbour is caught by the angle error, which equals the distance to the nearest training angle (to 0.25°,
   max 22.7°). It passes only within 2° of a training angle: 8.89% of test angles, exactly as expected. Its bob looks
   real (peak ≥ 0.95), so the ghost metric alone would miss it.
3. Cross-fade is caught by the ghost metric: halfway between training angles bob peak ≤ 0.48 with 2 blobs (2 blobs at
   47% of test angles). The centroid angle error is ≤ 0.68° everywhere: fooled, as predicted.

The bar for steps 4–5 (test grid):

| | passes | pixel MSE | median angle error | median bob peak |
|---|---|---|---|---|
| truth | 100% | 0 | 0.15° | 0.963 |
| nearest | 8.9% | 0.00961 | 11.25° | 0.949 |
| cross-fade | 9.5% | 0.00786 | 11.11° | 0.712 |

A model only counts as generating unseen angles if it passes far more than ~9% of the test angles; beating cross-fade's
pixel MSE alone is not enough (a blurry average can do that).

Figure: `figures/step_3_baselines.png`.

## Step 4 — `models.py`, `step4.py`: Model A, MLP angle → image (done)

Setup: MLP (cos θ, sin θ) → 256 → 256 → 1024 pixel logits (SiLU), BCE summed over pixels, Adam 1e-3, full batch of
the 8 training images, 20 000 steps (~40 s), seeds 0, 1, 2. The checkpoint kept is the best on the **validation**
angles (steps 9 000–12 000); the test grid was used once, in the check. 20 000 rather than 5 000 steps because the
validation pass fraction was still rising at 5 000 (it levels off at ~11%).

Two bugs found and fixed on the way: the network was built before the seed was set (biases not reproducible: now
built under the seed, and two retrains give identical weights), and the saved history held numpy floats that
`torch.load` refuses by default (now plain floats).

Check (`check_step4.py` → `runs/check_step4.log`): validity checks pass.
1. It learned the training set: all 8 training images pass for every seed, pixel MSE ≤ 2.3e-6.
2. Seeds agree: test pass fractions 0.1328, 0.1331, 0.1311 (spread 0.002).

Result on the 3600 unseen test angles (seed 0; the others agree):

| | passes | pixel MSE | median angle error | median bob peak |
|---|---|---|---|---|
| nearest | 8.9% | 0.00961 | 11.25° | 0.949 |
| cross-fade | 9.5% | 0.00786 | 11.11° | 0.712 |
| **model A** | **13.3%** | **0.00526** | 8.32° | 0.826 |

Model A beats both cheats on pixel MSE and passes slightly more often, but it has **not** learned to draw a pendulum
at a new angle:
- It passes only within 3.25° of a training angle (cross-fade: 2.25°), and nowhere else.
- Halfway between training angles its bob peak is 0.13–0.17, *worse* than the cross-fade's 0.48, and there is usually
  no blob at all: the bob fades out instead of moving.
- Its output is closer to the cross-fade than to the truth at 99.3–100% of test angles.

So model A is a smoothed cross-fade. Its pixel-MSE win is the trap step 3 predicted: fading both ghosts toward a dim
average costs less pixel error than drawing one bright bob in a slightly wrong place. An MLP that outputs all pixels
at once has no notion that pixels are neighbours, so "move the bob" is not something it can represent from 8
examples: it can only blend.

Figure: `figures/step_4_model_a.png` (true / model A / cross-fade images from 0° to 45°; pass fraction vs distance
to the nearest training angle; bob peak vs θ).

## Step 5 — `models.py`, `step5.py`: coordinate networks B1 and B2 (B2 done; B1 validity checks **fail**)

Both predict one pixel at a time with one MLP shared by every pixel (3 × 128, SiLU), trained exactly like model A
(8 images, BCE, Adam 1e-3, 20 000 full-batch steps, checkpoint chosen on the validation angles, seeds 0–2, ~5–6 min
each).
- **B1**: input (x, y, cos θ, sin θ), the pixel's position in the image frame plus the angle. It must discover how θ
  moves the pendulum.
- **B2**: input (u, v) = R(−θ)(x, y), the pixel's position in the rod's frame (u along the rod, v across it; the bob is
  at (1, 0) for every θ). It is told that θ rotates a rigid pendulum, not what the pendulum looks like. B2 is the
  **positive control**: if it failed, a B1 failure would point at our pipeline, not at B1.

Check (`check_step5.py` → `runs/check_step5.log`) stops at [1]: **B1 seed 1's training-image MSE is 4.1e-4**, above the
step-4 bound of 1e-4 (all 8 of its training images still pass). [2] would fail too: B1's test pass fractions spread
by 0.15 across seeds (bound 0.03). The histories (`runs/step5.log`) show why. B1's training is unstable: the
validation pass fraction jumps between steps (seed 1: 0.76 → 0.20 → 0.63) together with spikes in the training loss,
and seed 0 was still climbing at step 20 000. Seed 1's checkpoint was picked *at* a spike (step 14 000). So picking the
best of a noisy validation curve picks outliers, and B1 is not converged at this learning rate and step count.
B2 passes [1] (MSE ≤ 2.6e-6) and [3] (90° consistency 3e-6).

Results on the 3600 unseen test angles (B1 unvalidated, from an assert-free run of the same metrics):

| | passes | passes > 15° from a training angle | pixel MSE | median / max angle error |
|---|---|---|---|---|
| cross-fade | 9.5% | 0% | 0.0079 | 11.1° / 22.5° |
| model A | 13.1–13.3% | **0%** | 0.0053–0.0056 | 8.3° / 15.6° |
| B1, seeds 0 / 1 / 2 | 88 / 76 / 73% | 76 / 68 / 52% | 0.0006–0.0013 | 0.7° / 2.8–4.8° |
| **B2**, all seeds | **100%** | **100%** | 2e-6 | 0.15° / 0.45° (the truth's own values) |

- **B2** cannot be told apart from the truth by any metric: the same angle errors, bob peak ≥ 0.93, one blob
  everywhere. The task *is* solvable from 8 images.
- **B1 is the surprise.** I predicted it might blend like model A. It does not: it always draws exactly one blob, at
  a median angle error of 0.7°, including far from the training angles. It fails by drawing the bob a little dim
  (peak down to 0.66) or 2–5° off, never as ghosts. Sharing one network across pixels, which knows where each pixel
  is, lets it partly learn to move the bob from 8 examples. But how far it gets depends on the seed and the stopping
  point, so the B1 numbers are not yet a result.

**Next (proposed, not run):** train B1 to convergence: a learning rate decaying from 1e-3 to ~1e-5 (cosine) over
40 000 steps, keeping the *final* model rather than the best validation point, so that the noise is gone rather than
selected. Then rerun `check_step5.py` unchanged. Steps 1–4 and B2 stay as they are.
