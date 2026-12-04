"""Step 3 checks: is the task honest, and do the metrics catch both ways of cheating?

[0] Honesty of the split: no test angle is a training angle; the baselines reproduce the training images at the
    training angles (they use those 8 images and nothing else).
[1] The metrics accept the truth: true images pass at every test angle.
[2] Nearest-neighbour is caught by the angle error: its error equals the distance to the nearest training angle (up to
    22.5 deg), so it passes only within MAX_ANGLE_ERR of a training angle. Its bob looks real (bob_peak ~ 1), so the
    ghost metric alone would miss it.
[3] Cross-fade is caught by the ghost metric: halfway between training angles, bob_peak ~ 0.5 and there are 2 blobs.
    The step-1 centroid angle is fooled by it (error < 1 deg everywhere), which is why it is not the angle metric.
[4] The bar for steps 4-5: the baselines' pass fraction and pixel MSE on the test grid.
Writes figures/step_3_baselines.png.

Run (miniconda base): python check_step3.py > runs/check_step3.log
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from pendulum import R, render
from task import (BLOB_THRESH, MAX_ANGLE_ERR, MIN_BOB_PEAK, TRAIN_DEG, _PHI, circle_profile, crossfade, evaluate,
                  nearest, test_angles, train_set, val_angles, wrap_deg)

HERE = Path(__file__).parent
theta = test_angles()
deg = np.degrees(theta)
dist = np.abs(wrap_deg(deg[:, None] - TRAIN_DEG[None, :])).min(axis=1)  # distance to the nearest training angle (deg)
mid = dist > 22.5 - 0.1                                                  # the test angles halfway between two

# [0]
th_train, x_train = train_set()
val_dist = np.abs(wrap_deg(np.degrees(val_angles())[:, None] - TRAIN_DEG[None, :])).min()
print(f"[0] min distance test -> training angles {dist.min():.3f} deg, val -> training {val_dist:.3f} deg")
assert dist.min() > 0.04 and val_dist > 0, "[0] a test or validation angle is a training angle"
for f in (nearest, crossfade):
    assert np.array_equal(f(th_train), x_train), f"[0] {f.__name__} does not reproduce the training images"
print("    both baselines reproduce the 8 training images exactly at the training angles")

res = {name: evaluate(g, theta) for name, g in (("truth", render), ("nearest", nearest), ("cross-fade", crossfade))}

# [1]
t = res["truth"]
print(f"[1] truth: angle error max {t['angle_err'].max():.3f} deg, bob peak min {t['bob_peak'].min():.3f}, "
      f"blobs {np.unique(t['n_blobs'])}, passes {t['passed'].mean():.4f}")
assert t["passed"].all() and t["angle_err"].max() < 0.5 and t["bob_peak"].min() > 0.9, "[1] metrics reject the truth"

# [2]
n = res["nearest"]
dev = np.abs(n["angle_err"] - dist).max()
expect = len(TRAIN_DEG) * 2 * MAX_ANGLE_ERR / 360
print(f"[2] nearest: angle error max {n['angle_err'].max():.2f} deg; |angle error - distance to training angle| "
      f"max {dev:.2f} deg; bob peak min {n['bob_peak'].min():.3f}; passes {n['passed'].mean():.4f} "
      f"(expected {expect:.4f}: only within {MAX_ANGLE_ERR} deg of a training angle)")
assert abs(n["angle_err"].max() - 22.5) < 0.5 and dev < 0.5, "[2] angle error does not catch nearest-neighbour"
assert abs(n["passed"].mean() - expect) < 0.005, "[2] nearest-neighbour passes where it should not"
assert n["bob_peak"].min() > 0.9, "[2] expected nearest-neighbour's bob to look real"

# [3]
c = res["cross-fade"]
print(f"[3] cross-fade: centroid error max {c['centroid_err'].max():.2f} deg (fooled); halfway between training "
      f"angles: bob peak max {c['bob_peak'][mid].max():.3f}, blobs {np.unique(c['n_blobs'][mid])}; "
      f"2 blobs at {np.mean(c['n_blobs'] == 2):.3f} of test angles; passes {c['passed'].mean():.4f}")
assert c["centroid_err"].max() < 1.0, "[3] expected the centroid to be fooled by the cross-fade"
assert c["bob_peak"][mid].max() < 0.55 and (c["n_blobs"][mid] == 2).all(), "[3] ghost metric misses the cross-fade"
assert c["passed"].mean() < 0.15, "[3] cross-fade passes too often"

# [4]
print("[4] the bar for steps 4-5 (test grid, 3600 unseen angles):")
for name, r in res.items():
    print(f"    {name:10s}  passes {r['passed'].mean():6.4f}   pixel MSE mean {r['mse'].mean():.5f}   "
          f"angle error median {np.median(r['angle_err']):5.2f} deg   bob peak median {np.median(r['bob_peak']):.3f}")

# ---- figure
COL = {"truth": "black", "nearest": "#c0392b", "cross-fade": "#2a78d6"}
k = int(np.argmin(np.abs(deg - 22.5)))  # a test angle halfway between 0 and 45 deg
fig = plt.figure(figsize=(18, 5))
gs = fig.add_gridspec(1, 6, width_ratios=[1, 1, 1, 2.3, 2.3, 2.3], left=0.03, right=0.99, bottom=0.15, top=0.78,
                      wspace=0.35)
for i, (name, g) in enumerate((("truth", render), ("nearest", nearest), ("cross-fade", crossfade))):
    a = fig.add_subplot(gs[i])
    a.imshow(g(theta[k:k + 1])[0], cmap="gray", vmin=0, vmax=1, extent=(-R, R, -R, R))
    a.plot(np.sin(_PHI), -np.cos(_PHI), color="#f1c40f", lw=0.6, ls=":")
    a.set(xticks=[], yticks=[], title=f"{name}\n$\\theta$ = {deg[k]:.2f}°")
    a.title.set_color(COL[name])

a = fig.add_subplot(gs[3])
order = np.argsort(wrap_deg(np.degrees(_PHI)))  # plot phi in (-180, 180] so the bob at 0 deg is not split
for name, g in (("truth", render), ("nearest", nearest), ("cross-fade", crossfade)):
    prof = circle_profile(g(theta[k:k + 1]).astype(float))[0]
    a.plot(wrap_deg(np.degrees(_PHI))[order], prof[order], color=COL[name], lw=1.6, label=name)
a.axhline(MIN_BOB_PEAK, color="0.4", ls="--", lw=1)
a.axhline(BLOB_THRESH, color="0.4", ls=":", lw=1)
a.text(-38, MIN_BOB_PEAK + 0.02, "real bob", fontsize=9, color="0.3")
a.text(-38, BLOB_THRESH + 0.02, "blob", fontsize=9, color="0.3")
a.set(xlim=(-40, 80), ylim=(0, 1.08), xlabel=r"position $\varphi$ around the unit circle (deg)", ylabel="brightness",
      title=f"brightness around the unit circle at $\\theta$ = {deg[k]:.2f}°:\ncross-fade = two half-bright ghosts")
a.set_xticks(range(-30, 81, 15))
a.legend(loc="upper right", fontsize=9)
a.grid(alpha=0.3)

sel = deg < 90
a = fig.add_subplot(gs[4])
a.plot(deg[sel], n["angle_err"][sel], color=COL["nearest"], lw=1.6, label="nearest")
a.plot(deg[sel], c["angle_err"][sel], color=COL["cross-fade"], lw=1.6, ls="--", label="cross-fade")
a.plot(deg[sel], c["centroid_err"][sel], color=COL["cross-fade"], lw=1.2, ls=":", label="cross-fade, centroid angle")
a.plot(deg[sel], t["angle_err"][sel], color=COL["truth"], lw=1.2, label="truth")
a.axhline(MAX_ANGLE_ERR, color="0.4", ls="--", lw=1)
a.set(xlim=(0, 90), ylim=(0, 33), xticks=range(0, 91, 15), xlabel=r"input $\theta$ (deg)",
      ylabel="angle error of the bob (deg)", title="angle error catches both;\nthe centroid is fooled by cross-fade")
a.legend(loc="upper center", fontsize=9, ncol=2)
a.grid(alpha=0.3)

a = fig.add_subplot(gs[5])
for name in ("truth", "nearest", "cross-fade"):
    a.plot(deg[sel], res[name]["bob_peak"][sel], color=COL[name], lw=1.6, label=name)
a.axhline(MIN_BOB_PEAK, color="0.4", ls="--", lw=1)
a.set(xlim=(0, 90), ylim=(0.2, 1.05), xticks=range(0, 91, 15), xlabel=r"input $\theta$ (deg)",
      ylabel="bob peak brightness", title="ghost metric: cross-fade's bob\nhalves between training angles")
a.legend(loc="lower left", fontsize=9, ncol=3)
a.grid(alpha=0.3)
for ax in fig.axes[4:]:
    for d in (0, 45, 90):
        ax.axvline(d, color="#00b894", lw=2.5, alpha=0.35)
fig.suptitle("Step 3: two ways to cheat with 8 training images (green lines = training angles), "
             "and the metrics that catch them", x=0.03, ha="left", fontsize=14)
fig.savefig(HERE / "figures" / "step_3_baselines.png", dpi=130)
print("wrote figures/step_3_baselines.png")
print("All step-3 checks passed.")
