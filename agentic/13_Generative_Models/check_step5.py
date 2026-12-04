"""Step 5 checks: coordinate networks B1 (x, y, cos theta, sin theta) and B2 (rod frame u, v) vs model A.

Validity (asserted):
[1] Each model learned the training set: all 8 training images pass, pixel MSE < 1e-4 (the step-4 thresholds).
[2] Seeds agree: test pass fractions of the 3 seeds within 0.03, per model.
[3] B2's frame is coded right: the truth obeys image(theta + 90 deg) = rot90(image(theta)) exactly on this grid, and
    so must B2, for any weights (it sees only (u, v)). B1 and A are not forced to.
Result (reported):
[4] Test grid vs the step-3 bar, all models.
[5] Far from a training angle: pass fraction at test angles more than 15 deg from every training angle.
Writes figures/step_5_coordinate_nets.png.

Run (miniconda base): python check_step5.py > runs/check_step5.log
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models import ModelA, ModelB1, ModelB2, as_generator
from pendulum import R, render
from task import MIN_BOB_PEAK, TRAIN_DEG, crossfade, evaluate, nearest, test_angles, train_set, wrap_deg

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
MODELS = {"model A": ("a", ModelA), "B1 (x, y, angle)": ("b1", ModelB1), "B2 (rod frame)": ("b2", ModelB2)}


def load(tag, cls, seed):
    m = cls()
    m.load_state_dict(torch.load(HERE / "runs" / f"model_{tag}_seed{seed}.pt")["state_dict"])
    m.eval()
    return as_generator(m)


gens = {name: {s: load(tag, cls, s) for s in SEEDS} for name, (tag, cls) in MODELS.items()}
theta = test_angles()
deg = np.degrees(theta)
dist = np.abs(wrap_deg(deg[:, None] - TRAIN_DEG[None, :])).min(axis=1)  # distance to the nearest training angle (deg)
far = dist > 15

# [1]
th_train, _ = train_set()
for name, gs_ in gens.items():
    for s, g in gs_.items():
        r = evaluate(g, th_train)
        print(f"[1] {name:15s} seed {s}: training images pass {r['passed'].sum()}/8, pixel MSE max {r['mse'].max():.1e}")
        assert r["passed"].all() and r["mse"].max() < 1e-4, f"[1] {name} seed {s} did not learn the training images"

res = {name: {s: evaluate(g, theta) for s, g in gs_.items()} for name, gs_ in gens.items()}
base = {name: evaluate(g, theta) for name, g in (("truth", render), ("nearest", nearest), ("cross-fade", crossfade))}

# [2]
for name in gens:
    fr = [res[name][s]["passed"].mean() for s in SEEDS]
    print(f"[2] {name:15s} test pass fraction by seed {np.round(fr, 4)}: spread {np.ptp(fr):.4f}")
    assert np.ptp(fr) < 0.03, f"[2] {name}: seeds disagree"

# [3]
th90 = np.random.default_rng(3).uniform(0, 2 * np.pi, 100)
rot_err = lambda g: np.abs(g(th90 + np.pi / 2) - np.rot90(g(th90), axes=(1, 2))).max()
print(f"[3] max |image(theta + 90) - rot90(image(theta))|: truth {rot_err(render):.1e}, "
      + ", ".join(f"{name} {rot_err(gens[name][0]):.1e}" for name in gens))
assert rot_err(render) < 1e-6, "[3] the truth should be exactly 90-degree symmetric on this grid"
assert rot_err(gens["B2 (rod frame)"][0]) < 1e-4, "[3] B2 is not a function of the rod frame only"

# [4], [5]
print("[4] test grid, 3600 unseen angles (models: seed 0; [5] = pass fraction more than 15 deg from any training angle):")
rows = list(base.items()) + [(name, res[name][0]) for name in gens]
for name, r in rows:
    print(f"    {name:15s}  passes {r['passed'].mean():6.4f}   [5] far {r['passed'][far].mean():6.4f}   "
          f"pixel MSE mean {r['mse'].mean():.5f}   angle error median {np.median(r['angle_err']):5.2f} deg, "
          f"max {r['angle_err'].max():5.2f}   bob peak min {r['bob_peak'].min():.3f}")

# ---- figure (seed 0)
COL = {"truth": "black", "cross-fade": "#2a78d6", "model A": "#8e44ad", "B1 (x, y, angle)": "#e67e22",
       "B2 (rod frame)": "#00a37a"}
rows_img = [("truth", render)] + [(name, gens[name][0]) for name in gens]
show = np.radians([0, 11.25, 22.5, 33.75, 45])
fig = plt.figure(figsize=(17, 6.6))
gi = fig.add_gridspec(len(rows_img), 5, left=0.07, right=0.42, bottom=0.09, top=0.85, wspace=0.06, hspace=0.1)
gp = fig.add_gridspec(1, 2, left=0.49, right=0.99, bottom=0.09, top=0.85, wspace=0.28)
for i, (name, g) in enumerate(rows_img):
    imgs = g(show)
    for j in range(len(show)):
        a = fig.add_subplot(gi[i, j])
        a.imshow(imgs[j], cmap="gray", vmin=0, vmax=1, extent=(-R, R, -R, R))
        a.set(xticks=[], yticks=[])
        if i == 0:
            a.set_title(f"{np.degrees(show[j]):g}°" + (" (train)" if j in (0, 4) else ""), fontsize=10)
        if j == 0:
            a.set_ylabel(name.replace(" (", "\n("), color=COL[name], fontsize=10)

a = fig.add_subplot(gp[0])
edges = np.arange(0, 23, 0.5)
for name, r in [("cross-fade", base["cross-fade"])] + [(name, res[name][0]) for name in gens]:
    frac = [r["passed"][(dist >= lo) & (dist < lo + 0.5)].mean() for lo in edges[:-1]]
    a.step(edges[:-1] + 0.25, frac, where="mid", color=COL[name], lw=2,
           label=f"{name}: {100 * r['passed'].mean():.1f}% overall")
a.set(xlim=(0, 22.5), ylim=(-0.03, 1.05), xticks=range(0, 23, 3), xlabel="distance to the nearest training angle (deg)",
      ylabel="fraction of test angles that pass", title="far from the training angles,\nonly a model that knows θ rotates it passes")
a.legend(loc="center right", fontsize=9)
a.grid(alpha=0.3)

a = fig.add_subplot(gp[1])
sel = deg < 90
for name, r in [("truth", base["truth"]), ("cross-fade", base["cross-fade"])] + [(n, res[n][0]) for n in gens]:
    a.plot(deg[sel], r["bob_peak"][sel], color=COL[name], lw=1.3 if name in ("truth", "cross-fade") else 2, label=name)
a.axhline(MIN_BOB_PEAK, color="0.4", ls="--", lw=1)
for d in (0, 45, 90):
    a.axvline(d, color="0.75", lw=2.5, alpha=0.5)
a.set(xlim=(0, 90), ylim=(0, 1.05), xticks=range(0, 91, 15), xlabel=r"input $\theta$ (deg)",
      ylabel="bob peak brightness", title="bob peak brightness\n(grey lines = training angles)")
a.legend(loc="lower left", fontsize=9, ncol=2)
a.grid(alpha=0.3)
fig.suptitle("Step 5: coordinate networks trained on the same 8 images, tested on 3600 unseen angles",
             x=0.07, ha="left", fontsize=14)
fig.savefig(HERE / "figures" / "step_5_coordinate_nets.png", dpi=130)
print("wrote figures/step_5_coordinate_nets.png")
print("All step-5 validity checks passed.")
