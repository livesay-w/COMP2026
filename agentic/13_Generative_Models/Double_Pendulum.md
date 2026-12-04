# Double pendulum: generating images at unseen configurations (stage 2, planned)

Follow-on to `Pendulum_VAE.md` (steps 1–5). Started 2026-12-04 while step 5 trained. No training yet.

**Proposed goal:** the same question as the single pendulum, one dimension up. Train on a small set of images at
known (θ₁, θ₂) and generate the image at any unseen pair. The configuration space is now a torus (two angles), and the
second arm's position depends on *both* angles (it hangs from the moving elbow). Demo: feed the model a chaotic
trajectory θ₁(t), θ₂(t) from the integrator, none of it in training, and compare its frames with the true ones.

**Units:** natural units, m₁ = m₂ = 1, g = 1, ℓ₁ = ℓ₂ = ½ (full reach 1, the same image scale as the single
pendulum). Both angles from the downward vertical, CCW positive: elbow = ℓ₁(sin θ₁, −cos θ₁), tip = elbow +
ℓ₂(sin θ₂, −cos θ₂).

## Plan

| # | What | Consistency check |
|---|---|---|
| D1 | `double_pendulum.py`: renderer and equations of motion, RK4 (done) | See below |
| D2 | Task: training grid of K × K angle pairs, unseen test pairs (offset grid), validation set; metrics; baselines *nearest grid image* and *bilinear cross-fade of the 4 neighbours* | As in step 3: truth passes everywhere, each baseline is caught |
| D3 | Models: plain coordinate network f(x, y, cos θ₁, sin θ₁, cos θ₂, sin θ₂), and the B2 analogue f(u₁, v₁, u₂, v₂): the pixel's coordinates in the frame of arm 1 (about the pivot) and of arm 2 (about the elbow) | Training images learned; seeds agree; pass fraction vs distance to the nearest training pair |
| D4 | Demo: GIF of a chaotic trajectory, true vs generated; two starts 1e-9 apart drawn by the model as they diverge | Per-frame pass rate along the trajectory |

## Open decisions (for the student)

- **Training set size K × K.** 8 × 8 = 64 images matches the single pendulum's 45° spacing in each angle. The
  rod-frame model may need far fewer; how few is a natural "push" question.
- **Resolution.** At 32 × 32 the half-length arms are crude (bob width 0.1 = 1.25 pixels; see the D1 figure). 48 or
  64 pixels would look much better on a slide, at 2–4× the cost of the coordinate networks.
- **The metric needs one new idea.** The single-pendulum metric read the bob off the unit circle. Here the elbow is
  read off the circle r = ½ about the pivot, then the tip off the circle r = ½ about the *detected* elbow. Ambiguity:
  when θ₂ − θ₁ ≈ ±120° the tip also lies on the first circle (|tip| = 2ℓ cos(Δ/2) = ½), so the first circle shows two
  bright spots. The elbow is the one joined to the pivot by a rod (check brightness at r = ¼ along that direction).
  To be settled in D2 with its own check.
- **Is the D3 rod-frame model fair?** As for B2: it is told that each arm is rigid and how the angles move them, not
  what the arms look like. The plain model is the control.

## D1 — `double_pendulum.py`: renderer and equations of motion (done)

Image: two rods (peak 0.5) and two bobs (peak 1, width 0.1), max of the four, same grid as `pendulum.py`. Dynamics:
Lagrangian equations for point masses on massless rods, solved for the angular accelerations by Cramer's rule (the
mass matrix's determinant is ℓ₁²ℓ₂²m₂(m₁ + m₂ sin²Δ) > 0, never singular), then fixed-step RK4. Working step
**dt = 0.005**.

Check (`check_d1.py` → `runs/check_d1.log`; miniconda base, ~1 min): all pass.
1. Renderer: brightness ≥ 0.85 at the true elbow and tip (2000 random pairs); brightest pixel within 0.05 of a bob
   (pixel 0.081). Mirror symmetry, periodicity in each angle and the 90° rotation are exact.
2. Energy, chaotic start (θ₁, θ₂) = (2.0, 2.5) rad at rest, t = 100: max relative drift 6.5e-7 at dt = 0.005 and
   2.1e-8 at dt = 0.0025. The first attempt used dt = 0.01, which drifted 1.2e-5 and failed the pre-set 1e-6 bound;
   the integrator was not at fault (halving dt gave the 4th-order factor), so the working step became 0.005. The
   ratio is 31 rather than 16 because the two runs follow chaotically diverging trajectories, so their worst-case
   drifts are not like-for-like.
3. Normal modes at amplitude 1e-3: ω = 1.082392 (in phase, θ₂/θ₁ = +√2) and 2.613121 (opposite, −√2), against the
   textbook √((g/ℓ)(2 ∓ √2)) to 1e-7 and 2e-6; the motion stays in its mode to 1e-6. A sign or factor error in the
   coupling would shift these.
4. Chaos: two starts 1e-9 apart stay 2e-9 apart at low energy (0.2 rad) but separate to O(1) by t ≈ 30 at high
   energy, with growth rate (Lyapunov estimate) 0.80 per unit time.

Figure: `figures/d1_double_pendulum.png` (frames of the chaotic run with the tip's path; energy drift; separation of
nearby starts).
