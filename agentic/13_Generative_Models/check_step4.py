"""Step 4 checks: Model A (MLP, (cos theta, sin theta) -> image) on the step-3 test grid.

Validity (asserted: if these fail, the result below means nothing):
[1] It learned the training set: all 8 training images pass and their pixel MSE < 1e-4. A failure at unseen angles is
    then a failure to generalise, not undertraining.
[2] Not one lucky or unlucky seed: test pass fractions of the 3 seeds agree within 0.03.
Result (reported):
[3] Test grid vs the step-3 bar (truth, nearest, cross-fade).
[4] What Model A does between training angles: where it passes, the bob halfway between training angles, and whether
    its output is closer to the cross-fade than to the truth.
Writes figures/step_4_model_a.png.

Run (miniconda base): python check_step4.py > runs/check_step4.log
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from models import ModelA, as_generator
from pendulum import R, render
from task import MIN_BOB_PEAK, TRAIN_DEG, crossfade, evaluate, nearest, test_angles, train_set, wrap_deg

HERE = Path(__file__).parent
SEEDS = (0, 1, 2)
gens = {}
for s in SEEDS:
    m = ModelA()
    m.load_state_dict(torch.load(HERE / "runs" / f"model_a_seed{s}.pt")["state_dict"])
    m.eval()
    gens[s] = as_generator(m)

theta = test_angles()
deg = np.degrees(theta)
dist = np.abs(wrap_deg(deg[:, None] - TRAIN_DEG[None, :])).min(axis=1)  # distance to the nearest training angle (deg)
mid = dist > 22.4

# [1]
th_train, x_train = train_set()
for s, g in gens.items():
    r = evaluate(g, th_train)
    print(f"[1] seed {s}: training images pass {r['passed'].sum()}/8, pixel MSE max {r['mse'].max():.1e}")
    assert r["passed"].all() and r["mse"].max() < 1e-4, f"[1] seed {s} did not learn the training images"

res = {s: evaluate(g, theta) for s, g in gens.items()}
base = {name: evaluate(g, theta) for name, g in (("truth", render), ("nearest", nearest), ("cross-fade", crossfade))}

# [2]
fr = [res[s]["passed"].mean() for s in SEEDS]
print(f"[2] test pass fraction by seed {np.round(fr, 4)}: spread {np.ptp(fr):.4f}")
assert np.ptp(fr) < 0.03, "[2] seeds disagree"

# [3]
print("[3] test grid, 3600 unseen angles:")
rows = [(name, r) for name, r in base.items()] + [(f"model A, seed {s}", res[s]) for s in SEEDS]
for name, r in rows:
    print(f"    {name:16s}  passes {r['passed'].mean():6.4f}   pixel MSE mean {r['mse'].mean():.5f}   "
          f"angle error median {np.median(r['angle_err']):5.2f} deg   bob peak median {np.median(r['bob_peak']):.3f}")

# [4]
x_cf = crossfade(theta)
for s, g in gens.items():
    r = res[s]
    to_cf = ((g(theta) - x_cf) ** 2).mean(axis=(1, 2))
    print(f"[4] seed {s}: passes only within {dist[r['passed']].max():.2f} deg of a training angle "
          f"(cross-fade: {dist[base['cross-fade']['passed']].max():.2f}); halfway between training angles bob peak "
          f"mean {r['bob_peak'][mid].mean():.3f} (cross-fade {base['cross-fade']['bob_peak'][mid].mean():.3f}), "
          f"blobs {np.bincount(r['n_blobs'][mid], minlength=3)[:3]} (counts of 0/1/2); closer to cross-fade than to "
          f"truth at {np.mean(to_cf < r['mse']):.3f} of test angles (MSE to cross-fade {to_cf.mean():.5f}, "
          f"to truth {r['mse'].mean():.5f})")

# ---- figure (seed 0)
COL = {"truth": "black", "model A": "#8e44ad", "nearest": "#c0392b", "cross-fade": "#2a78d6"}
g0, r0 = gens[0], res[0]
show = np.radians([0, 11.25, 22.5, 33.75, 45])
fig = plt.figure(figsize=(17, 5.6))
gs = fig.add_gridspec(3, 5, left=0.06, right=0.46, bottom=0.11, top=0.83, wspace=0.08, hspace=0.12)
gp = fig.add_gridspec(1, 2, left=0.53, right=0.99, bottom=0.11, top=0.83, wspace=0.3)
for i, (name, g) in enumerate((("truth", render), ("model A", g0), ("cross-fade", crossfade))):
    imgs = g(show)
    for j in range(len(show)):
        a = fig.add_subplot(gs[i, j])
        a.imshow(imgs[j], cmap="gray", vmin=0, vmax=1, extent=(-R, R, -R, R))
        a.set(xticks=[], yticks=[])
        if i == 0:
            tag = " (train)" if j in (0, 4) else ""
            a.set_title(f"{np.degrees(show[j]):g}°{tag}", fontsize=10)
        if j == 0:
            a.set_ylabel(name, color=COL[name], fontsize=11)

a = fig.add_subplot(gp[0])
edges = np.arange(0, 23, 0.5)
centres = edges[:-1] + 0.25
for name, r in (("nearest", base["nearest"]), ("cross-fade", base["cross-fade"]), ("model A", r0)):
    frac = [r["passed"][(dist >= lo) & (dist < lo + 0.5)].mean() for lo in edges[:-1]]
    a.step(centres, frac, where="mid", color=COL[name], lw=2 if name == "model A" else 1.4,
           label=f"{name}: {100 * r['passed'].mean():.1f}% overall")
a.set(xlim=(0, 22.5), ylim=(-0.03, 1.05), xticks=range(0, 23, 3), xlabel="distance to the nearest training angle (deg)",
      ylabel="fraction of test angles that pass",
      title="model A passes only next to a training angle,\nlike the cheats")
a.legend(loc="upper right", fontsize=9)
a.grid(alpha=0.3)

a = fig.add_subplot(gp[1])
sel = deg < 90
for name, r in (("truth", base["truth"]), ("cross-fade", base["cross-fade"]), ("model A", r0)):
    a.plot(deg[sel], r["bob_peak"][sel], color=COL[name], lw=2 if name == "model A" else 1.4, label=name)
a.axhline(MIN_BOB_PEAK, color="0.4", ls="--", lw=1)
for d in (0, 45, 90):
    a.axvline(d, color="#00b894", lw=2.5, alpha=0.35)
a.set(xlim=(0, 90), ylim=(0, 1.05), xticks=range(0, 91, 15), xlabel=r"input $\theta$ (deg)",
      ylabel="bob peak brightness", title="between training angles model A's bob\nfades out, worse than the cross-fade")
a.legend(loc="lower left", fontsize=9)
a.grid(alpha=0.3)
fig.suptitle(f"Step 4: model A (MLP, angle → all pixels), trained on 8 images: {100 * r0['passed'].mean():.1f}% of "
             f"unseen angles pass, vs 9% for the cheats", x=0.06, ha="left", fontsize=14)
fig.savefig(HERE / "figures" / "step_4_model_a.png", dpi=130)
print("wrote figures/step_4_model_a.png")
print("All step-4 validity checks passed.")
