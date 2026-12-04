"""Step 1 checks: the rendered images really show a pendulum at angle theta, in the stated convention.

[1] theta read back from the brightness centroid matches the true theta (fails if sin/cos or a sign is swapped, or if
    the rod is not drawn from the pivot to the bob).
[2] Mirror symmetry: the image at -theta is the image at theta flipped left-right (fails if the x-axis or the angle
    convention is wrong).
[3] Periodicity: theta and theta + 2 pi give the same image.
[4] The brightest pixel (the bob) is within one pixel of (sin theta, -cos theta).
Also writes figures/step_1_images.png: sample images and the centroid-angle error.

Run (miniconda base): python check_step1.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pendulum import N, R, X, Y, centroid_angle, dataset, render

FIG = Path(__file__).parent / "figures"
FIG.mkdir(exist_ok=True)
PIX = 2 * R / (N - 1)

theta = np.linspace(0, 2 * np.pi, 3600, endpoint=False)
img = render(theta)

# [1]
err = np.angle(np.exp(1j * (centroid_angle(img) - theta)))  # wrapped to (-pi, pi]
print(f"[1] centroid angle - theta: max |error| = {np.degrees(np.abs(err).max()):.3f} deg over 3600 angles")
assert np.degrees(np.abs(err).max()) < 1.0

# [2]
mirror = np.abs(render(-theta) - img[:, :, ::-1]).max()
print(f"[2] max |image(-theta) - fliplr(image(theta))| = {mirror:.1e}")
assert mirror < 1e-6

# [3]
period = np.abs(render(theta + 2 * np.pi) - img).max()
print(f"[3] max |image(theta + 2 pi) - image(theta)| = {period:.1e}")
assert period < 1e-5

# [4]
flat = img.reshape(len(theta), -1).argmax(axis=1)
bx, by = X.ravel()[flat], Y.ravel()[flat]
miss = np.hypot(bx - np.sin(theta), by + np.cos(theta))
print(f"[4] brightest pixel vs (sin theta, -cos theta): max distance {miss.max():.3f} (one pixel = {PIX:.3f})")
assert miss.max() < PIX

th, data = dataset(10_000, seed=0)
th2, data2 = dataset(10_000, seed=0)
assert np.array_equal(data, data2) and np.array_equal(th, th2)
print(f"dataset: {data.shape}, values in [{data.min():.2f}, {data.max():.2f}], seeded (reproducible)")

# Figure: 8 samples across the circle, and the centroid error vs theta.
fig = plt.figure(figsize=(12, 4.2))
gs = fig.add_gridspec(2, 6, width_ratios=[1, 1, 1, 1, 0.9, 3.2], wspace=0.15, hspace=0.35)
for k, t in enumerate(np.linspace(0, 2 * np.pi, 8, endpoint=False)):
    a = fig.add_subplot(gs[k // 4, k % 4])
    a.imshow(render(t)[0], cmap="gray", vmin=0, vmax=1, extent=(-R, R, -R, R))
    a.plot(0, 0, "r+", ms=6)
    a.set_title(rf"$\theta$ = {np.degrees(t):.0f}°", fontsize=10)
    a.set_xticks([]), a.set_yticks([])
a = fig.add_subplot(gs[:, 5])
a.plot(np.degrees(theta), np.degrees(err), lw=1)
a.set(xlabel=r"true $\theta$ (deg)", ylabel="centroid angle − θ (deg)", xlim=(0, 360), xticks=range(0, 361, 90),
      title="angle read back from the image\n(4-fold ripple: the square pixel grid)")
a.grid(alpha=0.3)
fig.suptitle(f"Step 1: rendered pendulum, {N}×{N} pixels (pivot = red +; θ from the downward vertical, CCW)",
             x=0.02, y=1.08, ha="left")
fig.savefig(FIG / "step_1_images.png", dpi=130, bbox_inches="tight")
print("wrote figures/step_1_images.png")
print("All step-1 checks passed.")
