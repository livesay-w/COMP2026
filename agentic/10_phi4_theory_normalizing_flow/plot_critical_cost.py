"""Step 6d figure: the critical point and what it costs to sample there. Reads runs/critical_cost.npz (critical_cost.py),
the 6b Metropolis chains and the 7d/7f cluster chains.

  (a) Binder crossings locate m2_c (m2 plays the role of temperature: m2 > m2_c disordered/hot, m2 < m2_c ordered/cold).
  (b) CPU seconds per independent sample vs m2: Metropolis slows down at m2_c; cluster and flow points for comparison.
  (c) The same cost at m2_c vs L: Metropolis ~ L^(2+z), cluster ~ L^2, flow at L = 8 and 16. The L = 16 flow is the
      forward-KL one (6c attempt 4, 2M proposals: runs/crit_fkl_samples_L16_N2000000.npz); the reverse-KL L = 16 chain
      was biased. Its tau_int is a lower bound: it grew from 900 (500k) to 4500 (2M) as rarer, heavier proposals appeared.
  (d) CPU time to produce the 7f data (pair (128,256), Delta_sigma_eff to ± 0.0010) with and without each method.

Writes figures/step_6d_critical_cost.png.  Run with miniconda base: python plot_critical_cost.py
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from phi4 import tau_int
from quotient import THIN, load_sources
from reweight import Reweighter, u4_chi
from scan import binder_chi

HERE = Path(__file__).parent
d = np.load(HERE / "runs" / "critical_cost.npz")
M2_C, U4_ISING = float(d["m2_c"]), 0.61069

MET, CL, FLOW = "#2a78d6", "#eb6834", "#00b894"  # categorical: Metropolis, cluster, flow
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "font.size": 11,
                     "axes.spines.top": False, "axes.spines.right": False})

t_met = dict(zip(d["L_met"], d["t_met"]))
t_cl = dict(zip(d["L_cl"], d["t_cl"]))
t_flow = dict(zip(d["L_flow"], d["t_flow"]))
log_t = lambda L: np.interp(np.log(L), np.log(d["L_met"]), np.log(d["t_met"]))  # L = 12, 24 were not benchmarked
t_met_at = lambda L: t_met[L] if L in t_met else float(np.exp(log_t(L)))

# Flow at L = 16, m2 = -3.80: the forward-KL chain (6c attempt 4). Same architecture as the benchmarked 6c flow, so
# t_flow[16] is its time per proposal. Cost ratios at m2_c, L = 16, against Metropolis and cluster, for panel (d).
# tau from the 2M-proposal chain; a lower bound, since it was still growing with the chain length (6c long run).
fkl = np.load(HERE / "runs" / "crit_fkl_samples_L16_N2000000.npz")
fkl_m2, fkl_cost = float(fkl["m2"]), tau_int(fkl["M"][fkl["idx"]] ** 2) * t_flow[16]
ratio_met16 = fkl_cost / (d["tau_met_c"][list(d["L_fine"]).index(16)] * t_met[16])
ratio_cl16 = fkl_cost / (d["tau_cl_c"][list(d["L_cl"]).index(16)] * t_cl[16])
print(f"flow L=16 (forward KL): >= {fkl_cost:.2f} s per independent sample = >= {ratio_met16:.0f}x Metropolis, "
      f">= {ratio_cl16:.0f}x cluster")


def human(seconds):
    for unit, s in (("years", 365 * 86400), ("days", 86400), ("h", 3600), ("min", 60), ("s", 1), ("ms", 1e-3)):
        if seconds >= s:
            return f"{seconds / s:.3g} {unit}"
    return f"{seconds * 1e6:.3g} µs"


fig, axs = plt.subplots(2, 2, figsize=(14.5, 10.2))
(axA, axB), (axC, axD) = axs
fig.subplots_adjust(left=0.065, right=0.975, bottom=0.07, top=0.885, wspace=0.36, hspace=0.36)
fig.suptitle("Finding the critical point, and why plain Metropolis cannot get there at large L", x=0.065, ha="left",
             fontsize=15, y=0.975)
fig.text(0.065, 0.925, r"2D lattice $\phi^4$, $\lambda = 1$, lattice units. $m^2$ plays the role of temperature: "
         r"$m^2 > m^2_c$ disordered (hot), $m^2 < m^2_c$ ordered (cold).  Cost = $\tau_{\rm int}(M^2)$ × CPU time per "
         "update, one core.", color=MUTED, fontsize=10.5)

# ---- (a) Binder crossings
sizes = [8, 12, 16, 24, 32, 64, 128, 256]
shade = dict(zip(sizes, plt.cm.Greys(np.linspace(0.35, 1.0, len(sizes)))))
fine = np.load(HERE / "runs" / "scan_fine.npz")
handles_a = []
for L in sizes[:5]:
    U = np.array([binder_chi(m, L)[0] for m in fine[f"M_{L}"]])
    handles_a.append(axA.errorbar(fine["m2"], U[:, 0], yerr=U[:, 1], color=shade[L], marker="o", ms=4, lw=1.2, capsize=0,
                                  label=f"L = {L} (Metropolis)"))
cl = load_sources()["cluster"]
for L in sizes[5:]:
    g, M, E = cl[L]
    rw = Reweighter([e[::THIN] for e in E], g)
    Mc = np.concatenate([m[::THIN] for m in M])
    grid = np.linspace(g.min(), g.max(), 60)
    handles_a += axA.plot(grid, [u4_chi(rw, Mc, L, m2)[0] for m2 in grid], color=shade[L], lw=2.2,
                          label=f"L = {L} (cluster, reweighted)")
axA.axvline(M2_C, color=CL, lw=1.2, ls="--")
axA.axhline(U4_ISING, color=MUTED, lw=0.8, ls=":")
axA.text(M2_C - 0.004, 0.42, rf"$m^2_c = {M2_C}$", color=INK, fontsize=10, ha="right")
axA.text(-3.703, U4_ISING + 0.006, "Ising $U_4^* = 0.6107$", color=MUTED, fontsize=9, ha="right")
axA.annotate("", xy=(-3.95, 0.30), xytext=(-3.86, 0.30), arrowprops=dict(arrowstyle="->", color=MUTED))
axA.text(-3.905, 0.31, "ordered (cold)", color=MUTED, fontsize=9, ha="center")
axA.annotate("", xy=(-3.70, 0.30), xytext=(-3.79, 0.30), arrowprops=dict(arrowstyle="->", color=MUTED))
axA.text(-3.745, 0.31, "disordered (hot)", color=MUTED, fontsize=9, ha="center")
axA.set(xlim=(-3.95, -3.70), ylim=(0.28, 0.68), xlabel=r"$m^2$", ylabel=r"Binder cumulant $U_4$")
axA.set_title("(a) all sizes cross at one point: the critical point", loc="left", fontsize=11.5)
axA.legend(handles=handles_a, frameon=False, fontsize=8.5, loc="lower left", bbox_to_anchor=(0, 0.09), ncol=2)

# ---- (b) cost per independent sample vs m2
coarse_m2 = d["met_coarse_m2"]
for L, alpha in ((8, 0.55), (16, 1.0)):
    cost = d[f"met_coarse_tau_{L}"] * t_met_at(L)
    axB.semilogy(coarse_m2, cost, color=MET, alpha=alpha, lw=2, marker="o", ms=3.5)
for L, alpha in ((16, 1.0), (32, 0.55)):
    cost = d[f"cl_tau_{L}"] * t_cl[L]
    axB.semilogy(d[f"cl_m2_{L}"], cost, color=CL, alpha=alpha, lw=0, marker="s", ms=6, mec=SURFACE, mew=1)
axB.semilogy(d["flow_m2_L8"], d["flow_tau_L8"] * t_flow[8], color=FLOW, alpha=0.55, lw=0, marker="D", ms=6.5,
             mec=SURFACE, mew=1)
axB.semilogy([fkl_m2], [fkl_cost], color=FLOW, lw=0, marker="D", ms=6.5, mec=SURFACE, mew=1)
axB.axvline(M2_C, color=CL, lw=1.2, ls="--")
axB.set(xlim=(-5.6, -1.9), xlabel=r"$m^2$", ylabel="CPU seconds per independent sample")
axB.set_title("(b) critical slowing down: Metropolis cost peaks at $m^2_c$", loc="left", fontsize=11.5)
axB.grid(True, which="major", color=GRID, lw=0.8)
handles = [plt.Line2D([], [], color=MET, lw=2, marker="o", ms=3.5, label="Metropolis (L = 8 light, 16 dark)"),
           plt.Line2D([], [], color=CL, lw=0, marker="s", ms=6, label="cluster (L = 16 dark, 32 light)"),
           plt.Line2D([], [], color=FLOW, lw=0, marker="D", ms=6.5, label="normalizing flow (L = 8 light, 16 dark)")]
axB.legend(handles=handles, frameon=False, fontsize=9, loc="upper right", bbox_to_anchor=(1, 0.86))

# ---- (c) cost at m2_c vs L
Lf = d["L_fine"]
axC.loglog(Lf, d["tau_met_c"] * np.array([t_met_at(L) for L in Lf]), color=MET, lw=0, marker="o", ms=7, mec=SURFACE,
           mew=1.5, label="Metropolis, measured")
Lx = np.array([8, 16, 32, 64, 128, 256])
axC.loglog(Lx, np.exp(d["logA"]) * Lx ** d["z"] * np.array([t_met[L] for L in Lx]), color=MET, lw=1.5, ls="--",
           label=rf"Metropolis, $\tau \propto L^{{{float(d['z']):.2f}}}$ extrapolated")
axC.loglog(d["L_cl"], d["tau_cl_c"] * d["t_cl"], color=CL, lw=2, marker="s", ms=7, mec=SURFACE, mew=1.5,
           label=r"cluster, measured ($\tau \approx 20$ at every L)")
axC.loglog([8], [d["flow_tau_L8"][-1] * t_flow[8]], color=FLOW, lw=0, marker="D", ms=8, mec=SURFACE, mew=1.5,
           label="normalizing flow, L = 8")
axC.loglog([16], [fkl_cost], color=FLOW, lw=0, marker="D", ms=8, mec=SURFACE, mew=1.5,
           label="normalizing flow, L = 16 (forward KL, 6c): lower bound")
axC.annotate("", xy=(16, fkl_cost * 4), xytext=(16, fkl_cost * 1.25), arrowprops=dict(arrowstyle="->", color=FLOW, lw=1.5))
axC.set_ylim(5e-3, 3e3)  # headroom so the legend clears the flow point's lower-bound arrow
ratio = np.exp(d["logA"]) * 256 ** d["z"] * t_met[256] / (d["tau_cl_c"][-1] * t_cl[256])
axC.annotate(f"× {ratio:,.0f}", xy=(256, d["tau_cl_c"][-1] * t_cl[256] * ratio ** 0.5), color=INK, fontsize=11,
             ha="right", xytext=(-8, 0), textcoords="offset points")
axC.vlines(256, d["tau_cl_c"][-1] * t_cl[256], d["tau_cl_c"][-1] * t_cl[256] * ratio, color=MUTED, lw=1)
axC.set(xlabel="lattice size L", ylabel="CPU seconds per independent sample at $m^2_c$")
axC.set_xticks(Lx, [str(L) for L in Lx])
axC.minorticks_off()
axC.set_title("(c) at the critical point: the cluster algorithm removes the slowdown", loc="left", fontsize=11.5)
axC.grid(True, which="major", color=GRID, lw=0.8)
axC.legend(frameon=False, fontsize=9, loc="upper left")

# ---- (d) CPU time for the 7f data
labels, secs = list(d["ladder_labels"]), d["ladder_seconds"]
order = [labels.index(k) for k in ("Metropolis, linear interpolation", "Metropolis + reweighting",
                                   "cluster, linear interpolation", "cluster + reweighting")]
colors = [MET, MET, CL, CL]
hatch = ["//", "", "//", ""]
y = np.arange(4)[::-1] + 1
for yy, i, c, hh in zip(y, order, colors, hatch):
    axD.barh(yy, secs[i], color=c if not hh else SURFACE, edgecolor=c, hatch=hh, lw=1.5, height=0.62)
    axD.text(secs[i] * 1.25, yy, human(secs[i]), va="center", fontsize=10.5, color=INK)
axD.text(1.2 * 3600, 0, f"not run at L = 128, 256. At L = 16 (forward KL on cluster samples, 6c) one sample\n"
         f"costs ≥ {ratio_met16:.0f}× Metropolis, ≥ {ratio_cl16:.0f}× cluster: rare heavy proposals stall the chain",
         va="center", fontsize=9.5, color=MUTED)
short = {"Metropolis, linear interpolation": "Metropolis\n+ linear interp.", "Metropolis + reweighting":
         "Metropolis\n+ reweighting", "cluster, linear interpolation": "cluster\n+ linear interp.",
         "cluster + reweighting": "cluster\n+ reweighting"}
axD.set_yticks(list(y) + [0], [short[labels[i]] for i in order] + ["normalizing\nflow"])
axD.set_ylim(-0.6, 4.5)
axD.set_xscale("log")
ref = {"1 hour": 3600, "1 day": 86400, "1 month": 30 * 86400, "1 year": 365 * 86400, "10 years": 3650 * 86400}
axD.set_xticks(list(ref.values()), list(ref))
axD.minorticks_off()
axD.set_xlim(3600, 3650 * 86400 * 3)
axD.grid(True, axis="x", color=GRID, lw=0.8)
axD.set_xlabel("CPU time, one core")
axD.set_title(rf"(d) CPU time for the L = 128, 256 data of 7f ($\Delta\sigma_{{\rm eff}}$ to ± 0.0010)", loc="left",
              fontsize=11.5)
axD.text(0.99, 0.36, f"hatched: linear interpolation between grid\npoints needs {float(d['rw_factor']):.1f}× more samples "
         "for the\nsame error. Metropolis bars use the\nextrapolated τ (no chains this large).", transform=axD.transAxes,
         ha="right", va="center", fontsize=9, color=MUTED)

fig.savefig(HERE / "figures" / "step_6d_critical_cost.png", dpi=130)
print("wrote figures/step_6d_critical_cost.png")
