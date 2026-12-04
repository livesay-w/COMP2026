"""Step 2 checks: does the VAE's latent space recover the pendulum angle, and only that?

On held-out data (seed 1) and on a fine grid of 3600 angles. The VAE was never shown theta; theta is used here only to
judge it.
[1] Reconstruction: the angle read back (step 1's centroid method) from the *decoded* image matches theta. Expected: 95th
    percentile < 3 deg for d = 2 and 3. For d = 1 a line cannot hold a circle without a cut, so large errors are expected
    near the cut (reported, not asserted).
[2] Active dimensions: mean KL per latent dimension on held-out data. With d = 3 offered, the VAE should switch one off
    (KL < 0.1 nats) and keep two.
[3] The loop: for d = 2 (and the two active dimensions of d = 3), the latent means mu(theta) wind exactly once around
    their centre as theta goes round, with every step turning the same way (monotonic), and never pass near the centre.
[4] No memorisation: held-out reconstruction within 2% of training.
Writes figures/step_2_latent.png.

Run (miniconda base): python check_step2.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from pendulum import centroid_angle, dataset, render
from vae import VAE, loss_terms

HERE = Path(__file__).parent
torch.manual_seed(0)

models = {}
for d in (1, 2, 3):
    saved = torch.load(HERE / "runs" / f"vae_d{d}.pt")
    m = VAE(d)
    m.load_state_dict(saved["state_dict"])
    m.eval()
    models[d] = (m, saved["history"])

theta_test, x_test = dataset(2_000, seed=1)
x_test = torch.from_numpy(x_test)
grid = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
x_grid = torch.from_numpy(render(grid))


def wrap(a):
    return np.angle(np.exp(1j * a))


def recon_angle_error(m, x, theta):
    """|angle of decoded mean image - theta| in degrees. Decodes the posterior mean mu (no sampling noise)."""
    with torch.no_grad():
        mu, _ = m.encode(x)
        img = torch.sigmoid(m.decode(mu)).numpy()
    return np.degrees(np.abs(wrap(centroid_angle(img) - theta)))


def loop_stats(mu):
    """mu (n, 2) along the theta grid. Returns (winding number, fraction of steps turning the majority way,
    min / max distance from the centre, latent angle phi(theta))."""
    c = mu.mean(axis=0)
    phi = np.arctan2(mu[:, 1] - c[1], mu[:, 0] - c[0])
    dphi = wrap(np.diff(np.append(phi, phi[0])))  # closes the loop: last grid point back to the first
    winding = dphi.sum() / (2 * np.pi)
    mono = np.mean(np.sign(dphi) == np.sign(winding))
    r = np.hypot(*(mu - c).T)
    return winding, mono, r.min() / r.max(), phi


results = {}
for d, (m, hist) in models.items():
    err = recon_angle_error(m, x_test, theta_test)
    with torch.no_grad():
        kl_dim = loss_terms(m, x_test)[1].mean(0).numpy()
        mu_grid = m.encode(x_grid)[0].numpy()
    gap = abs(hist["rec_test"][-1] - hist["rec_train"][-1]) / hist["rec_train"][-1]
    results[d] = dict(err=err, kl=kl_dim, mu=mu_grid)
    print(f"--- d = {d}: final rec train/test {hist['rec_train'][-1]:.2f} / {hist['rec_test'][-1]:.2f} (gap {100 * gap:.1f}%), "
          f"KL per dim {np.round(kl_dim, 3)}")
    print(f"    [1] reconstructed-angle error: median {np.median(err):.2f} deg, 95th pct {np.percentile(err, 95):.2f} deg, "
          f"max {err.max():.1f} deg, fraction > 10 deg: {np.mean(err > 10):.3f}")
    assert gap < 0.02, "[4] held-out reconstruction differs from training"
    if d >= 2:
        assert np.percentile(err, 95) < 3, f"[1] d={d}: reconstructions do not keep the angle"
        active = np.argsort(kl_dim)[::-1][:2]
        winding, mono, rr, phi = loop_stats(mu_grid[:, np.sort(active)])
        results[d].update(active=np.sort(active), phi=phi, winding=winding)
        print(f"    [3] loop in latent dims {np.sort(active)}: winding number {winding:+.3f}, monotonic steps {mono:.4f}, "
              f"min/max radius {rr:.2f}")
        assert abs(abs(winding) - 1) < 1e-6 and mono == 1.0 and rr > 0.2, f"[3] d={d}: latent means do not form a loop"
    if d == 3:
        off = kl_dim.min()
        print(f"    [2] active dims {results[3]['active']} (KL {np.round(np.sort(kl_dim)[::-1][:2], 2)}), "
              f"switched off: KL {off:.4f} nats")
        assert off < 0.1 and np.sort(kl_dim)[-2] > 1.0, "[2] d=3 should keep exactly two informative dimensions"

# ---- figure
fig, axs = plt.subplots(1, 3, figsize=(15, 4.6))
fig.subplots_adjust(left=0.05, right=0.98, bottom=0.14, top=0.8, wspace=0.3)
a = axs[0]
mu2 = results[2]["mu"]
sc = a.scatter(mu2[:, 0], mu2[:, 1], c=np.degrees(grid), cmap="hsv", s=4, vmin=0, vmax=360)
fig.colorbar(sc, ax=a, label=r"true $\theta$ (deg)", ticks=range(0, 361, 90))
for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):  # thumbnails of the decoded image at 8 points of the loop
    k = int(round(t / (2 * np.pi) * len(grid))) % len(grid)
    with torch.no_grad():
        img = torch.sigmoid(models[2][0].decode(torch.from_numpy(mu2[k:k + 1]))).numpy()[0]
    c = mu2.mean(0)
    pos = c + 1.45 * (mu2[k] - c)
    w = 0.09 * np.ptp(mu2, axis=0).max()
    a.imshow(img, cmap="gray", extent=(pos[0] - w, pos[0] + w, pos[1] - w, pos[1] + w), zorder=3)
a.set(xlabel="$z_1$", ylabel="$z_2$", aspect="equal", title="d = 2: latent means $\\mu(\\theta)$ form a loop\n"
      "(thumbnails: decoded images around it)")
a.margins(0.35)

a = axs[1]
phi = np.unwrap(results[2]["phi"])
phi = (phi - phi[0]) * np.sign(results[2]["winding"])
a.plot(np.degrees(grid), np.degrees(phi), lw=2, label="d = 2")
a.plot([0, 360], [0, 360], color="0.6", ls=":", lw=1, label="latent angle = θ")
a.set(xlabel=r"true $\theta$ (deg)", ylabel="angle around the latent loop (deg)", xlim=(0, 360), ylim=(0, 360),
      xticks=range(0, 361, 90), yticks=range(0, 361, 90),
      title=f"winds once ({results[2]['winding']:+.0f}), monotonic:\nthe loop is an angle coordinate")
a.legend(loc="upper left")
a.grid(alpha=0.3)

a = axs[2]
for d, col in ((1, "#c0392b"), (2, "#2a78d6"), (3, "#00b894")):
    err = recon_angle_error(models[d][0], x_grid, grid)
    a.semilogy(np.degrees(grid), np.maximum(err, 1e-3), lw=1.2, color=col, label=f"d = {d}")
a.set(xlabel=r"true $\theta$ (deg)", ylabel="angle error of the reconstruction (deg)", xlim=(0, 360),
      xticks=range(0, 361, 90), ylim=(1e-2, 300),
      title="d = 1 must cut the circle somewhere;\nd = 2 and 3 do not")
a.legend()
a.grid(alpha=0.3, which="both")
fig.suptitle("Step 2: a VAE trained on single pendulum frames, never told θ", x=0.05, ha="left", fontsize=14)
fig.savefig(HERE / "figures" / "step_2_latent.png", dpi=130)
print("wrote figures/step_2_latent.png")
print("All step-2 checks passed.")
