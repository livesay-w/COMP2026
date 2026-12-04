# Week 13 agentic session — Generative Models: project ideas

**Status (2026-12-04):** **1. the pendulum** chosen; the project log is `Pendulum_VAE.md`. Not a portfolio project, so
the scope can stay modest: one clean result with a consistency check is enough.

Builds on Tuesday's manual session (`notebooks/13_Generative_Models.ipynb`): KL divergence, autoencoder, and VAE on
MNIST and galaxies. All four ideas are VAEs on images, where the latent space should recover the physics.

---

## 1. Pendulum: a VAE that learns the degrees of freedom (preferred)

Render small images of a simple pendulum (natural units: g = ℓ = m = 1, so ω₀ = 1) and train a VAE on them.

**Step A: single frames.** One image shows only the angle θ, so there is one degree of freedom. θ lives on a circle,
which can't be laid out in a 1D latent space without a cut. In a 2D latent space the images should form a **loop**.
- *Check:* the angle around the latent loop vs the true θ (a monotonic map, with one full turn per 2π). The
  reconstruction loss should be poor with 1 latent dimension and good with 2, and gain nothing from 3.

**Step B: pairs of consecutive frames.** Two frames also show the velocity, so the input carries (θ, θ̇).
- *Check:* encode real trajectories (integrated exactly or with RK4). In latent space they should trace closed
  curves that match the exact constant-energy contours E = ½θ̇² − cos θ: the phase portrait, learned from pictures.

**Visuals:**
- a walk around the latent loop, decoded into an animation of the pendulum swinging (GIF);
- new pendulum images decoded from random latent points;
- the latent phase portrait next to the exact one.

**Optional push:** the double pendulum (4 degrees of freedom; does the loss drop at 4?), or a latent direction that
tracks the energy.

## 2. Hydrogen orbitals

Images of 2D slices of |ψ_nlm|² (e.g. 1s, 2p, 3d at random orientations), so the VAE works on images rather than 3D
points. With raw 3D points a VAE would just be density estimation, a job flows do better.
- *Check:* the latent space clusters by (n, l); decoded slices keep the right number and placement of nodes;
  interpolating between clusters morphs one orbital into another.
- Cool visuals, but the checks are weaker than the pendulum's.

## 3. Kepler orbits

Images of planetary orbits with random eccentricity e and orientation ω.
- *Check:* the latent space recovers e and ω (recovered vs true e). Generated orbits are still ellipses with the
  Sun at a focus (fit an ellipse to each generated image).

## 4. Double-slit interference

Interference patterns for random slit separation d and wavelength λ (at fixed screen distance).
- *Check:* fringe spacing depends only on λ/d, so the VAE should find one dominant latent direction, and it should
  track λ/d. A second direction appears only if something else varies, such as the single-slit envelope from the
  slit width.
