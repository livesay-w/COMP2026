"""Step 1c figures from runs/metropolis_demo.npz (metropolis_demo.py): Metropolis time fractions vs e^(-S) on the 2x2 lattice.

  figures/step_1c_metropolis_vs_action.gif   the chain growing from 30 to 10^6 sweeps
  figures/step_1c_metropolis_vs_action.png   the final frame

Panels: (a) the walk in the plane of two neighbouring sites over the exact marginal density; (b) the one-site histogram vs
the exact marginal (the double well); (c) fraction of sweeps spent in each 4D box vs that box's action S_b, against the
exact e^(-S_b) h^4 / Z. Grey/black = exact, blue = Metropolis.

Run with miniconda base: python plot_metropolis_demo.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

HERE = Path(__file__).parent
d = np.load(HERE / "runs" / "metropolis_demo.npz")
configs, box, S_box = d["configs"], d["box"], d["S_box"].ravel()
u, h, R, logZ = d["u"], float(d["h"]), float(d["R"]), float(d["logZ"])
N = len(configs)
sites = configs.reshape(N, 4)

DATA, NOW = "#2a78d6", "#eb6834"  # Metropolis (blue), current state (orange)
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

frames = np.unique(np.logspace(np.log10(30), np.log10(N), 72).astype(int))
TRAIL = 120
hist_edges = np.linspace(-R, R, 57)
S_line = np.linspace(S_box.min() - 0.5, S_box.min() + 22, 100)
S_bins = np.arange(S_box.min(), S_line[-1], 0.5)
S_bin_of_box = np.digitize(S_box, S_bins)  # 1 .. len(S_bins) - 1 inside, others outside the plot
S_mid = 0.5 * (S_bins[1:] + S_bins[:-1])
boxes_per_bin = np.bincount(S_bin_of_box, minlength=len(S_bins) + 1)[1:len(S_bins)]

fig, (axA, axB, axC) = plt.subplots(1, 3, figsize=(15, 4.9), gridspec_kw=dict(width_ratios=[1, 1.1, 1.3]))
fig.subplots_adjust(left=0.05, right=0.985, bottom=0.14, top=0.8, wspace=0.28)

# (a) the walk over the exact density of two neighbouring sites
axA.contourf(u, u, d["pair_density"].T, levels=12, cmap="Greys", alpha=0.75)
axA.set(xlim=(-R, R), ylim=(-R, R), aspect="equal", xlabel=r"$\phi_{(0,0)}$", ylabel=r"$\phi_{(0,1)}$  (its neighbour)")
axA.set_title("(a) the walk, over exact $e^{-S}$ density", loc="left", fontsize=11)
trail, = axA.plot([], [], color=DATA, lw=1, alpha=0.7)
now = axA.scatter([], [], s=70, color=NOW, edgecolor=SURFACE, linewidth=2, zorder=5)

# (b) one-site marginal: histogram vs exact
widths = np.diff(hist_edges)
bars = axB.bar(hist_edges[:-1], np.zeros(len(widths)), width=widths * 0.9, align="edge", color=DATA, alpha=0.85)
axB.plot(u, d["site_density"], color=INK, lw=2, label="exact")
axB.set(xlim=(-R, R), ylim=(0, 1.15 * d["site_density"].max()), xlabel=r"$\phi_x$ (any site)", ylabel="probability density")
axB.set_title("(b) one site: the double well", loc="left", fontsize=11)
axB.legend(handles=[axB.lines[0], plt.Rectangle((0, 0), 1, 1, color=DATA, alpha=0.85)], labels=["exact", "Metropolis"],
           frameon=False, loc="upper center")

# (c) time fraction vs action of every 4D box
axC.semilogy(S_line, np.exp(-S_line + 4 * np.log(h) - logZ), color=INK, lw=2, label=r"exact  $h^4 e^{-S}/Z$")
pts = axC.scatter([], [], s=9, color=DATA, alpha=0.3, linewidth=0, label="Metropolis, one dot per visited box")
avg = axC.scatter([], [], s=42, color=DATA, edgecolor=SURFACE, linewidth=1.5, zorder=4,
                  label="Metropolis, average over all boxes\nin an $S$ bin (unvisited count as 0)")
floor, = axC.plot([], [], color=MUTED, lw=1, ls=":")
floor_txt = axC.text(S_line[-1], 1, "visited once", color=MUTED, fontsize=9, ha="right", va="bottom")
axC.set(xlim=(S_line[0], S_line[-1]), ylim=(1e-9, 0.05), xlabel=r"action $S_b$ of the box",
        ylabel="fraction of sweeps spent in box")
axC.set_title("(c) time spent vs action, 4D boxes of side 0.4", loc="left", fontsize=11)
axC.grid(True, which="major", color=GRID, lw=0.8)
axC.legend(frameon=False, loc="lower left", fontsize=9.5)

head = fig.suptitle("", x=0.05, ha="left", fontsize=14, y=0.97)
fig.text(0.05, 0.86, rf"phi4.metropolis on a 2$\times$2 periodic lattice, $m^2 = {float(d['m2']):g}$, $\lambda = {float(d['lam']):g}$, "
         rf"local updates only (no flip), acceptance {float(d['acc']):.2f}.  Lattice units.", color=MUTED, fontsize=10)


def draw(n):
    head.set_text(f"Metropolis spends time in proportion to $e^{{-S}}$:   {n:,} sweeps")
    seg = configs[max(0, n - TRAIL):n].reshape(-1, 4)
    trail.set_data(seg[:, 0], seg[:, 1])
    now.set_offsets(seg[-1:, :2])
    dens = np.histogram(sites[:n].ravel(), bins=hist_edges, density=True)[0]
    for b, v in zip(bars, dens):
        b.set_height(v)
    counts = np.bincount(box[:n], minlength=len(S_box))
    seen = counts > 0
    pts.set_offsets(np.c_[S_box[seen], counts[seen] / n])
    time_per_bin = np.bincount(S_bin_of_box, weights=counts, minlength=len(S_bins) + 1)[1:len(S_bins)]
    ok = time_per_bin > 0
    avg.set_offsets(np.c_[S_mid[ok], time_per_bin[ok] / boxes_per_bin[ok] / n])
    floor.set_data(S_line[[0, -1]], [1 / n, 1 / n])
    floor_txt.set_y(1 / n)
    return trail, now, pts, avg, floor, floor_txt, head, *bars


def frame_rgb(n):
    draw(n)
    fig.canvas.draw()
    return np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()


# GIF with one palette for every frame, built from the last frame plus solid swatches of the mark colours. Pillow's
# per-frame quantisation (matplotlib's PillowWriter) dropped the orange current-state dot, which covers only a few pixels.
fig.set_dpi(72)
imgs = [frame_rgb(n) for n in frames]
swatches = np.vstack([np.full((30, imgs[-1].shape[1], 3), [int(c[i:i + 2], 16) for i in (1, 3, 5)], dtype=np.uint8)
                      for c in (DATA, NOW, INK, MUTED, SURFACE, GRID)])
palette = Image.fromarray(np.vstack([imgs[-1], swatches])).quantize(colors=256)
gif = [Image.fromarray(a).quantize(palette=palette, dither=Image.Dither.NONE) for a in imgs]
gif[0].save(HERE / "figures" / "step_1c_metropolis_vs_action.gif", save_all=True, append_images=gif[1:] + [gif[-1]] * 20,
            duration=125, loop=0)
draw(frames[-1])
fig.savefig(HERE / "figures" / "step_1c_metropolis_vs_action.png", dpi=130)
print("wrote figures/step_1c_metropolis_vs_action.gif and .png")
