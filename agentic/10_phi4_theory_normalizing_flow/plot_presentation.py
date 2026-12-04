"""Presentation plots: one "what goes wrong / what fixes it" figure per slide, in figures/presentation/.

  01 acceptance_rule        accept everything / accept only downhill / Metropolis, on the 2x2 lattice of step 1c (new runs, s)
  02 metropolis_vs_action   copy of the step 1c GIF and PNG
  03 global_flip            local updates stuck in one well vs local + global flip, L = 32 broken phase (new runs, s)
  04 critical_point         one size at a time (fluctuation peaks drift with L) vs Binder crossing (6a/6b, 7d/7f chains)
  05 critical_slowing_down  |M| along the Metropolis chain at m2_c: L = 8 vs L = 32 (6b chains)
  06 cost_at_critical_point copy of the step 6d figure
  07 flow_training          untrained vs trained flow vs Metropolis, L = 8, m2 = -2 (step 5 samples + a short Metropolis run)
  08 flow_blind_spot        flow proposals vs Metropolis at m2 = -3.80: L = 8 covers, L = 16 has the hole, L = 16 with
                            forward KL reaches it but rare heavy proposals stall the chain (6c attempts 3 and 4, 2M run)
  09 cluster_vs_metropolis  |M| per CPU second at L = 32, m2 = -3.825: Metropolis vs cluster (6b, 7d chains, 6d timings)
  10 what_a_cluster_is      one Swendsen-Wang step on an L = 64 field at m2_c (new run, s)
  11 result                 Delta_sigma_eff: Metropolis-reachable pairs vs with the cluster algorithm (runs/quotient.npz)

Every figure checks the numbers it shows (printed as [NN]); several reproduce values already in the step write-ups.
Lattice units, lam = 1. RNGs seeded. Run with miniconda base (numpy, scipy, matplotlib): python plot_presentation.py  (~1 min)
"""
import shutil
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from cluster import bonds, clusters, update
from delta_sigma import jk_err
from phi4 import checkerboard_np, local_action, metropolis, metropolis_magnetization, tau_int
from quotient import COLS, THIN, load_quotient, load_sources
from reweight import Reweighter, u4_chi
from scan import binder_chi

HERE = Path(__file__).parent
RUNS, FIG = HERE / "runs", HERE / "figures"
OUT = FIG / "presentation"
OUT.mkdir(exist_ok=True)
LAM, STEP, M2_C, U4_ISING = 1.0, 1.5, -3.8234, 0.61069

MET, CL, FLOW = "#2a78d6", "#eb6834", "#00b894"  # categorical: Metropolis, cluster, flow (as in step 6d)
BAD = "#8f8d87"  # the broken / naive version of a method
INK, MUTED, SURFACE, GRID = "#0b0b0b", "#52514e", "#fcfcfb", "#e4e3df"
CLUSTER_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2", "#ec4647"]
FIELD = dict(cmap="RdBu_r", vmin=-2.0, vmax=2.0)
plt.rcParams.update({"figure.facecolor": SURFACE, "axes.facecolor": SURFACE, "text.color": INK, "axes.labelcolor": INK,
                     "xtick.color": MUTED, "ytick.color": MUTED, "axes.edgecolor": MUTED, "font.size": 13,
                     "axes.spines.top": False, "axes.spines.right": False, "axes.titlesize": 14,
                     "axes.titlelocation": "left", "legend.frameon": False})
cost = np.load(RUNS / "critical_cost.npz")
t_met, t_cl = dict(zip(cost["L_met"], cost["t_met"])), dict(zip(cost["L_cl"], cost["t_cl"]))
fine = np.load(RUNS / "scan_fine.npz")


def header(fig, title, sub):
    fig.suptitle(title, x=0.04, ha="left", fontsize=17, y=0.975)
    fig.text(0.04, 0.93, sub, color=MUTED, fontsize=12, va="top")


def save(fig, name):
    fig.savefig(OUT / f"presentation_{name}.png", dpi=150)
    plt.close(fig)
    print(f"    wrote figures/presentation/presentation_{name}.png", flush=True)


def tag(ax, text, color):
    """Bold 'BEFORE' / 'AFTER' style label in the top-right corner of a panel."""
    ax.text(0.98, 0.97, text, transform=ax.transAxes, ha="right", va="top", fontsize=12, fontweight="bold", color=color)


# ---------------------------------------------------------------- 01: why the acceptance rule matters
def acceptance_rule():
    d = np.load(RUNS / "metropolis_demo.npz")
    m2, u, dens = float(d["m2"]), d["u"], d["site_density"]
    exact_phi2 = np.trapezoid(u**2 * dens, u) / np.trapezoid(dens, u)
    B, N, KEEP = 4000, 2000, 200  # independent 2x2 chains, sweeps each, keep sweeps >= KEEP (every 10th)
    masks = [checkerboard_np(2, 0), checkerboard_np(2, 1)]
    rules = {"accept every move\n(a random walk)": lambda dS, r: np.ones_like(dS, bool),
             "accept only downhill moves\n(an optimizer)": lambda dS, r: dS < 0,
             "Metropolis: accept with\nprobability min(1, e$^{-\\Delta S}$)": lambda dS, r: np.log(r) < -dS}
    runs = {}
    for k, (name, rule) in enumerate(rules.items()):
        rng = np.random.default_rng(10 + k)
        phi = rng.normal(size=(B, 2, 2))
        phi2_t, kept = np.empty(N), []
        for t in range(N):
            for mask in masks:
                nbr = sum(np.roll(phi, s, axis=a) for a in (1, 2) for s in (1, -1))
                prop = phi + STEP * rng.uniform(-1, 1, size=phi.shape)
                dS = local_action(prop, nbr, m2, LAM) - local_action(phi, nbr, m2, LAM)
                phi = np.where(mask & rule(dS, rng.random(phi.shape)), prop, phi)
            phi2_t[t] = np.mean(phi**2)
            if t >= KEEP and t % 10 == 0:
                kept.append(phi.copy())
        runs[name] = (phi2_t, np.stack(kept, axis=1))  # kept: (B, n_kept, 2, 2)

    walk, down, metro = (runs[n] for n in rules)
    per_chain = np.mean(metro[1] ** 2, axis=(1, 2, 3))
    z = (per_chain.mean() - exact_phi2) / (per_chain.std(ddof=1) / np.sqrt(B))
    print(f"[01] <phi^2>: Metropolis {per_chain.mean():.4f} vs exact {exact_phi2:.4f} (z = {z:+.2f});  downhill "
          f"{down[0][-1]:.3f} (the minimum of S is phi^2 = 1.25);  random walk {walk[0][-1]:.0f} and growing")
    assert abs(z) < 4 and abs(down[0][-1] - 1.25) < 0.05 and walk[0][-1] > 100

    fig, axs = plt.subplots(2, 3, figsize=(15, 8.4), gridspec_kw=dict(height_ratios=[1.25, 1]))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.08, top=0.8, wspace=0.25, hspace=0.42)
    header(fig, "The acceptance rule is what makes Metropolis sample $e^{-S}$",
           rf"Same proposals ($\phi_x \to \phi_x + $ uniform$(-1.5, 1.5)$), three rules for accepting them.  2×2 lattice, "
           rf"$m^2 = {m2:g}$, $\lambda = 1$; {B} independent chains each.  Black = exact.")
    edges = np.linspace(-2.8, 2.8, 57)
    for j, (name, (phi2_t, kept)) in enumerate(runs.items()):
        good = j == 2
        color = MET if good else BAD
        x = kept.ravel()
        counts = np.histogram(x, bins=edges)[0]
        a = axs[0, j]
        a.bar(edges[:-1], counts / (x.size * np.diff(edges)), width=np.diff(edges) * 0.9, align="edge", color=color)
        a.plot(u, dens, color=INK, lw=2)
        a.set(xlim=(-2.8, 2.8), ylim=(0, 2.2), xlabel=r"$\phi_x$ (any site)")
        a.set_title(name, fontsize=13)
        tag(a, "CORRECT" if good else "WRONG", MET if good else MUTED)
        if j == 0:
            a.set_ylabel("probability density")
            a.text(0, 1.5, f"only {np.mean(np.abs(x) < 2.8):.0%} of samples\nare on this plot:\nthe walk drifts off forever",
                   ha="center", fontsize=11, color=MUTED)
        if j == 1:
            a.text(0, 1.5, "every chain freezes in the\nnearest minimum of $S$:\nno fluctuations at all", ha="center",
                   fontsize=11, color=MUTED, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=3))
        b = axs[1, j]
        b.loglog(np.arange(1, N + 1), phi2_t, color=color, lw=2.2)
        b.axhline(exact_phi2, color=INK, ls="--", lw=1.2)
        b.set(ylim=(0.6, 3e3), xlabel="sweeps")
        b.text(1.3, exact_phi2 * 1.25, rf"exact $\langle\phi^2\rangle = {exact_phi2:.3f}$", fontsize=10.5, color=INK)
        b.grid(True, which="major", color=GRID, lw=0.8)
        if j == 0:
            b.set_ylabel(r"$\langle\phi^2\rangle$ over all chains")
    save(fig, "01_acceptance_rule")


# ---------------------------------------------------------------- 03: the global flip
def global_flip():
    L, m2, N = 32, -4.5, 3000
    M_loc = metropolis_magnetization(L, m2, LAM, N, 3000, STEP, np.random.default_rng(1), flip=False)[0]
    M_flip = metropolis_magnetization(L, m2, LAM, N, 3000, STEP, np.random.default_rng(1), flip=True)[0]
    f_loc, f_flip = np.mean(M_loc > 0), np.mean(M_flip > 0)
    absM = np.mean(np.abs(M_loc)), np.mean(np.abs(M_flip))
    print(f"[03] fraction with M > 0: local {f_loc:.3f}, with flip {f_flip:.3f} (exact 0.5);  <|M|> {absM[0]:.4f} vs "
          f"{absM[1]:.4f} (the flip leaves |M| alone)")
    assert min(f_loc, 1 - f_loc) < 0.01 and abs(f_flip - 0.5) < 0.05 and abs(absM[0] / absM[1] - 1) < 0.02

    fig, axs = plt.subplots(1, 2, figsize=(15, 5.6), sharey=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.14, top=0.74, wspace=0.08)
    header(fig, r"The global flip $\phi \to -\phi$ lets the chain visit both wells",
           rf"L = {L}, $m^2 = {m2:g}$ (ordered phase), $\lambda = 1$.  $S$ is unchanged by the flip, so it is always "
           "accepted.  Exact: half the time M > 0, ⟨M⟩ = 0.")
    for a, M, good, name, f in ((axs[0], M_loc, False, "local updates only", f_loc),
                                (axs[1], M_flip, True, "local updates + global flip", f_flip)):
        color = MET if good else BAD
        a.plot(np.arange(N), M, ".", ms=2.5, color=color)
        a.axhline(0, color=INK, ls="--", lw=1)
        a.axhline(M.mean(), color=color, lw=2.5)
        a.text(N * 0.5, M.mean() + (0.08 if good else -0.14), rf"$\langle M\rangle = {M.mean():+.2f}$",
               ha="center", fontsize=12, color=INK, bbox=dict(facecolor=SURFACE, edgecolor="none", pad=2))
        a.set(ylim=(-1.15, 1.3), xlabel="sweep", xlim=(0, N))
        a.set_title(f"{name}: M > 0 in {f:.0%} of sweeps", fontsize=13)
        tag(a, "AFTER" if good else "BEFORE", MET if good else MUTED)
    axs[0].set_ylabel("magnetization M")
    axs[0].text(N / 2, -0.55, "stuck in the M > 0 well for the whole run", ha="center", color=MUTED, fontsize=12)
    save(fig, "03_global_flip")


# ---------------------------------------------------------------- 04: finding the critical point
def peak(x, y):
    """Vertex of the parabola through the largest point of y and its two neighbours."""
    i = int(np.clip(np.argmax(y), 1, len(y) - 2))
    c = np.polyfit(x[i - 1:i + 2], y[i - 1:i + 2], 2)
    return -c[1] / (2 * c[0]), np.polyval(c, -c[1] / (2 * c[0]))


def critical_point():
    coarse = np.load(RUNS / "scan_coarse.npz")
    sources = [(8, coarse), (16, coarse), (24, fine), (32, fine)]  # 6a's wide grid resolves the small-L peaks
    shade = dict(zip([8, 12, 16, 24, 32, 64, 128, 256], plt.cm.Greys(np.linspace(0.35, 1.0, 8))))
    fig, (aL, aR) = plt.subplots(1, 2, figsize=(15, 6.2))
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.12, top=0.78, wspace=0.22)
    header(fig, "One lattice size gives the wrong critical point; comparing sizes gives the right one",
           r"$m^2$ plays the role of temperature: $m^2 > m^2_c$ disordered (hot), $m^2 < m^2_c$ ordered (cold).  "
           r"Fluctuation $\chi' = V(\langle M^2\rangle - \langle|M|\rangle^2)$; Binder $U_4 = 1 - \langle M^4\rangle/3\langle M^2\rangle^2$.")
    peaks = []
    for L, d in sources:
        M = d[f"M_{L}"].astype(np.float64)
        chip = L * L * (np.mean(M**2, axis=1) - np.mean(np.abs(M), axis=1) ** 2)
        x0, y0 = peak(d["m2"], chip)
        peaks.append(x0)
        aL.plot(d["m2"], chip / y0, color=shade[L], lw=2, marker="o", ms=4)
        aL.plot([x0], [1.0], marker="v", ms=11, color=MET, mec=SURFACE, mew=1.5)
        aL.plot([x0, x0], [1.02, 1.06 + 0.07 * len(peaks)], color=MUTED, lw=0.8)
        aL.text(x0, 1.07 + 0.07 * len(peaks), f"L = {L}", ha="center", fontsize=10.5, color=INK)
    print("[04] fluctuation peak per L: " + ", ".join(f"L={L}: {p:.3f}" for (L, _), p in zip(sources, peaks))
          + f"  (all above m2_c = {M2_C}, moving toward it)")
    assert np.all(np.diff(peaks) < 0) and min(peaks) > M2_C
    aL.axvline(M2_C, color=CL, ls="--", lw=1.5)
    aL.text(M2_C + 0.02, 0.32, rf"true $m^2_c = {M2_C}$", ha="right", fontsize=11.5, color=INK)
    aL.axvspan(-3.95, -3.70, color=GRID, alpha=0.6, lw=0)
    aL.text(-3.89, 0.02, "zoom:\nright\npanel", ha="center", fontsize=9.5, color=MUTED)
    aL.set(xlim=(-4.6, -2.8), ylim=(-0.02, 1.42), xlabel=r"$m^2$", ylabel=r"$\chi'$ / its peak value")
    aL.set_yticks([0, 0.25, 0.5, 0.75, 1.0])
    aL.text(-4.05, 1.25, "L = 8, 16: wide grid of 6a\nL = 24, 32: fine grid of 6b", fontsize=10, color=MUTED, ha="left")
    aL.set_title("BEFORE: one size at a time, the peak (▼) sits at a\ndifferent $m^2$ for every L", fontsize=13)
    aL.invert_xaxis()

    for L in (8, 12, 16, 24, 32):
        U = np.array([binder_chi(m, L)[0] for m in fine[f"M_{L}"]])
        aR.errorbar(fine["m2"], U[:, 0], yerr=U[:, 1], color=shade[L], marker="o", ms=4, lw=1.4, capsize=0,
                    label=f"L = {L}")
    cl = load_sources()["cluster"]
    for L in (64, 128, 256):
        g, M, E = cl[L]
        rw = Reweighter([e[::THIN] for e in E], g)
        Mc = np.concatenate([m[::THIN] for m in M])
        grid = np.linspace(g.min(), g.max(), 50)
        aR.plot(grid, [u4_chi(rw, Mc, L, x)[0] for x in grid], color=shade[L], lw=2.6, label=f"L = {L}")
    aR.axvline(M2_C, color=CL, ls="--", lw=1.5)
    aR.axhline(U4_ISING, color=MUTED, ls=":", lw=1)
    aR.text(-3.705, U4_ISING + 0.008, "Ising value 0.611", ha="left", fontsize=10.5, color=MUTED)
    aR.set(xlim=(-3.70, -3.95), ylim=(0.28, 0.68), xlabel=r"$m^2$", ylabel=r"Binder cumulant $U_4$")
    aR.set_title(f"AFTER: $U_4$ of every L passes through one point,\n$m^2_c = {M2_C}$", fontsize=13)
    h, lab = aR.get_legend_handles_labels()
    order = np.argsort([int(t.split("= ")[1]) for t in lab])
    aR.legend([h[k] for k in order], [lab[k] for k in order], fontsize=10, ncol=2, loc="lower right")
    save(fig, "04_critical_point")


# ---------------------------------------------------------------- 05: critical slowing down
def critical_slowing_down():
    i = int(np.argmin(np.abs(fine["m2"] - M2_C)))
    N = 20_000
    fig, axs = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.11, top=0.8, hspace=0.35)
    header(fig, "Critical slowing down: near $m^2_c$ a big lattice changes slowly under local updates",
           rf"Metropolis chains of step 6b at $m^2 = {fine['m2'][i]:g}$ (next to $m^2_c$), same number of sweeps.  "
           r"$\tau$ = sweeps per independent sample, $\tau_{\rm int}(M^2)$.")
    for a, L in ((axs[0], 8), (axs[1], 32)):
        M = fine[f"M_{L}"][i].astype(np.float64)
        tau = tau_int(M**2)
        assert np.isclose(tau, cost[f"met_fine_tau_{L}"][i])
        a.plot(np.arange(N), np.abs(M[:N]), color=MET, lw=0.8)  # Metropolis blue, as on every slide
        a.set(ylim=(0, 1.12), xlim=(0, N), ylabel=r"$|M|$")
        a.set_title(f"L = {L}:  τ ≈ {tau:.0f} sweeps  →  {N / tau:.0f} independent samples in {N:,} sweeps",
                    fontsize=13)
        a.plot([N * 0.84, N * 0.84 + tau], [1.03, 1.03], color=INK, lw=5, solid_capstyle="butt")
        a.text(N * 0.84 + tau + 150, 1.03, "= one τ", va="center", fontsize=11)
    print(f"[05] tau_int(M^2) at m2 = {fine['m2'][i]}: L=8 {tau_int(fine['M_8'][i].astype(float) ** 2):.0f}, "
          f"L=32 {tau_int(fine['M_32'][i].astype(float) ** 2):.0f} sweeps (match runs/critical_cost.npz)")
    axs[1].set_xlabel("sweep")
    save(fig, "05_critical_slowing_down")


# ---------------------------------------------------------------- 07: training the flow
def action_np(phi, m2, lam):
    kinetic = 0.5 * sum((np.roll(phi, -1, axis=a) - phi) ** 2 for a in (-2, -1))
    return (kinetic + 0.5 * m2 * phi**2 + lam * phi**4).sum(axis=(-2, -1))


def flow_training():
    sym = np.load(RUNS / "sym_samples.npz")
    L, m2 = int(sym["L"]), float(sym["m2"])
    V = L * L
    raw = sym["flow_phi"].astype(np.float64)
    noise = np.random.default_rng(5).normal(size=raw.shape)  # the flow is the identity at initialisation (step 3)
    met = metropolis(L, m2, LAM, 20_000, 1_000, STEP, np.random.default_rng(6), flip=True)[0]
    S = {k: action_np(v, m2, LAM) / V for k, v in (("noise", noise), ("flow", raw), ("met", met))}
    print(f"[07] <S/V>: untrained flow {S['noise'].mean():.3f} (exact for N(0,1) noise: 4), trained flow "
          f"{S['flow'].mean():.3f}, Metropolis {S['met'].mean():.3f}")
    assert abs(S["noise"].mean() - 4) < 0.01 and abs(S["flow"].mean() / S["met"].mean() - 1) < 0.05

    fig = plt.figure(figsize=(15, 7.4))
    fig.subplots_adjust(left=0.05, right=0.98, bottom=0.1, top=0.82)
    header(fig, "Training turns the flow from a noise generator into a $\\phi^4$ sampler",
           rf"L = {L}, $m^2 = {m2:g}$, $\lambda = 1$.  Before training the flow is the identity, so it outputs its input noise."
           "  Trained by reverse KL (step 5).")
    gs = fig.add_gridspec(2, 4, width_ratios=[1, 1, 1, 2.3], hspace=0.35, wspace=0.18)
    for j, (k, title, color) in enumerate((("noise", "BEFORE: untrained flow", BAD), ("flow", "AFTER: trained flow", FLOW),
                                           ("met", "target: Metropolis", INK))):
        for r in range(2):
            a = fig.add_subplot(gs[r, j])
            a.imshow({"noise": noise, "flow": raw, "met": met}[k][100 + 997 * r], **FIELD)
            a.set(xticks=[], yticks=[])
            for s in a.spines.values():
                s.set(visible=True, color=color, lw=3)
            if r == 0:
                a.set_title(title, fontsize=12, color=INK)
    a = fig.add_subplot(gs[:, 3])
    bins = np.logspace(np.log10(0.05), np.log10(15), 140)
    a.hist(S["noise"], bins=bins, density=True, color=BAD, alpha=0.6, label=f"untrained flow: ⟨S/V⟩ = {S['noise'].mean():.2f}")
    a.hist(S["flow"], bins=bins, density=True, histtype="step", lw=2.5, color=FLOW,
           label=f"trained flow: ⟨S/V⟩ = {S['flow'].mean():.3f}")
    a.hist(S["met"], bins=bins, density=True, histtype="step", lw=2, ls="--", color=INK,
           label=f"Metropolis: ⟨S/V⟩ = {S['met'].mean():.3f}")
    a.set(xscale="log", xlabel="action per site S/V  (log scale)", ylabel="density", yticks=[])
    a.set_title("the trained flow's action lands on the target's", fontsize=13)
    a.legend(fontsize=11, loc="upper right")
    fig.text(0.05, 0.03, r"Field colour: $\phi_x$ from −2 (blue) to +2 (red).  Two samples per row.", color=MUTED, fontsize=11)
    save(fig, "07_flow_training")


# ---------------------------------------------------------------- 08: the flow's blind spot
def flow_blind_spot():
    i = int(np.flatnonzero(np.isclose(fine["m2"], -3.80))[0])
    fig, axs = plt.subplots(1, 3, figsize=(15, 6), sharey=True)
    fig.subplots_adjust(left=0.06, right=0.985, bottom=0.12, top=0.72, wspace=0.07)
    header(fig, "Reverse-KL training leaves a blind spot at L = 16; forward KL reaches it, but only just",
           r"$m^2 = -3.80$ (next to $m^2_c$), $\lambda = 1$; symmetrized flow (step 6c) vs the Metropolis chain of step "
           "6b. Accept/reject reweights what the flow proposes; it cannot fix a\nregion the flow never proposes. Reverse "
           "KL only scores the flow's own samples, so nothing tells it about the gap. Forward KL on 6000 cluster-algorithm\n"
           "configurations reaches it, but proposals there are so rare that each one carries a huge weight and holds "
           "the chain: one independent sample costs ≥ 250× Metropolis.")
    edges = np.linspace(-1.1, 1.1, 89)
    # (panel, L, samples file, title prefix, outcome): outcome "works" / "fails" / "covered"
    panels = ((axs[0], 8, "crit_sym_samples_L8_N500000.npz", "L = 8, reverse KL", "works"),
              (axs[1], 16, "crit_sym_samples_L16_N500000.npz", "L = 16, reverse KL", "fails"),
              (axs[2], 16, "crit_fkl_samples_L16_N2000000.npz", "L = 16, + forward KL", "covered"))
    for a, L, fname, name, outcome in panels:
        c = np.load(RUNS / fname)
        good = outcome != "fails"
        M_met = fine[f"M_{L}"][i].astype(np.float64)
        (U_met, e_met), (U_fl, e_fl) = binder_chi(M_met, L)[0], binder_chi(c["M"][c["idx"]], L)[0]
        zU = (U_fl - U_met) / np.hypot(e_met, e_fl)
        hole = np.min(np.abs(c["M"]))
        a.hist(M_met, bins=edges, density=True, color=GRID, label="Metropolis ($e^{-S}$)")
        a.hist(c["M"], bins=edges, density=True, histtype="step", lw=2.5, color=FLOW if good else CL,
               label="flow proposals")
        # Floor 1e-5: one proposal in one bin is 1 / (N * 0.025) = 8e-5 (500k) or 2e-5 (2M), so even the rarest show.
        a.set(yscale="log", ylim=(1e-5, 120), xlim=(-1.1, 1.1), xlabel="magnetization M")
        verdict = {"works": f"$U_4$ agrees (z = {zU:+.1f})", "fails": f"$U_4$ off by z = {zU:+.1f}",
                   "covered": f"$U_4$ z = {zU:+.1f}, error unreliable"}[outcome]
        a.set_title(f"{name}: {verdict}", fontsize=12.5)
        tag(a, {"works": "WORKS", "fails": "FAILS", "covered": "COVERED,\nHEAVY WEIGHTS"}[outcome],
            FLOW if outcome == "works" else CL)
        a.legend(fontsize=10, loc="upper left")
        if outcome == "fails":
            a.axvspan(-hole, hole, color=CL, alpha=0.12, lw=0)
            a.text(0, 8, f"no proposal\nwith |M| < {hole:.2f}", ha="center", fontsize=11.5, color=INK)
        if outcome == "covered":
            # Longest stretch the chain sat on one proposal, and that proposal's |M| (6c long run: 51k steps, |M| 0.18).
            starts = np.concatenate([[0], np.flatnonzero(np.diff(c["idx"]) != 0) + 1])
            runs = np.diff(np.concatenate([starts, [len(c["idx"])]]))
            k = int(np.argmax(runs))
            stuck, M_stuck = int(runs[k]), float(c["M"][c["idx"][starts[k]]])
            a.axvline(M_stuck, color=CL, lw=1.2, ls="--")
            a.text(M_stuck + 0.03, 1.5e-4, f"one proposal at\n|M| = {abs(M_stuck):.2f} held\nthe chain for\n"
                   f"{stuck:,} steps", fontsize=10, color=INK, va="center")
            print(f"[08] {name}: longest stuck stretch {stuck} of {len(c['idx'])} steps, on a proposal with M = {M_stuck:+.3f}")
            assert hole < 0.1, "forward-KL flow should propose inside the old |M| < 0.26 gap"
        print(f"[08] {name}: U4 flow MCMC {U_fl:.3f} ± {e_fl:.3f} vs Metropolis {U_met:.3f} ± {e_met:.3f} "
              f"(z = {zU:+.1f});  smallest |M| proposed {hole:.3f}")
        assert (abs(zU) < 3) if good else (zU > 3 and hole > 0.2)
    axs[0].set_ylabel("density (log scale)")
    save(fig, "08_flow_blind_spot")


# ---------------------------------------------------------------- 09: cluster vs Metropolis
def cluster_vs_metropolis():
    L, m2, T = 32, -3.825, 3.0  # T: CPU seconds shown for each algorithm
    i = int(np.flatnonzero(np.isclose(fine["m2"], m2))[0])
    g, M_cl_all, _ = load_sources()["cluster"][L]
    M_met = fine[f"M_{L}"][i].astype(np.float64)
    M_cl = M_cl_all[int(np.flatnonzero(np.isclose(g, m2))[0])].astype(np.float64)
    fig, axs = plt.subplots(2, 1, figsize=(15, 6.6), sharex=True)
    fig.subplots_adjust(left=0.07, right=0.98, bottom=0.11, top=0.8, hspace=0.35)
    header(fig, "The cluster algorithm removes critical slowing down",
           rf"L = {L}, $m^2 = {m2}$ (next to $m^2_c$).  Both chains shown for the same {T:g} s of one CPU core "
           f"(Metropolis sweep {t_met[L] * 1e3:.2f} ms, cluster update {t_cl[L] * 1e3:.2f} ms, step 6d).")
    out = []
    for a, M, t, name, color, label in ((axs[0], M_met, t_met[L], "local Metropolis", MET, "BEFORE"),
                                        (axs[1], M_cl, t_cl[L], "cluster (Metropolis sweep + Swendsen–Wang)", CL, "AFTER")):
        n = int(T / t)
        tau = tau_int(M**2)
        out.append(tau * t)
        a.plot(np.arange(n) * t, np.abs(M[:n]), color=color, lw=0.8)
        a.set(ylim=(0, 0.85), xlim=(0, T), ylabel=r"$|M|$")
        a.set_title(f"{name}:  τ = {tau:.0f} steps = {tau * t * 1e3:.0f} ms  →  {T / (tau * t):.0f} independent "
                    f"samples in {T:g} s", fontsize=13)
        tag(a, label, MUTED if label == "BEFORE" else CL)
    print(f"[09] L={L}, m2={m2}: CPU seconds per independent sample: Metropolis {out[0]:.3f}, cluster {out[1]:.4f}"
          f"  (ratio {out[0] / out[1]:.0f})")
    assert np.isclose(tau_int(M_met**2), cost[f"met_fine_tau_{L}"][i]) and out[0] / out[1] > 5
    axs[1].set_xlabel("CPU seconds (one core)")
    save(fig, "09_cluster_vs_metropolis")


# ---------------------------------------------------------------- 10: what a cluster update does
def what_a_cluster_is():
    L = 64
    rng = np.random.default_rng(7)
    phi = rng.normal(size=(L, L))
    masks = [checkerboard_np(L, 0), checkerboard_np(L, 1)]
    for _ in range(500):  # thermalise at m2_c
        phi, _ = update(phi, masks, M2_C, LAM, STEP, rng)
    bond = bonds(phi, rng)
    labels, n = clusters(bond)
    sizes = np.bincount(labels.ravel(), minlength=n)
    big = np.argsort(sizes)[::-1][:len(CLUSTER_COLORS)]
    sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    while sign[big[0]] > 0:  # illustration: show a draw in which the largest cluster flips (probability 1/2), as labelled
        sign = np.where(rng.random(n) < 0.5, -1.0, 1.0)
    new = phi * sign[labels]
    same_sign = all(np.all(phi[b] * np.roll(phi, -1, axis=ax)[b] > 0) for ax, b in enumerate(bond))
    print(f"[10] L={L}: {n} clusters, largest {sizes[big[0]]} sites ({sizes[big[0]] / L**2:.0%});  |phi| unchanged: "
          f"{np.array_equal(np.abs(new), np.abs(phi))};  bonds only join equal signs: {same_sign};  "
          f"flipped sites = flipped clusters: {np.array_equal(new != phi, sign[labels] < 0)}")
    assert np.array_equal(np.abs(new), np.abs(phi)) and same_sign and np.array_equal(new != phi, sign[labels] < 0)

    fig, axs = plt.subplots(1, 3, figsize=(15, 6.9))
    fig.subplots_adjust(left=0.02, right=0.98, bottom=0.2, top=0.8, wspace=0.08)
    header(fig, "One cluster update: group aligned neighbours, then flip whole groups at once",
           rf"L = {L} at $m^2_c$.  Neighbours with the same sign are bonded with probability $1 - e^{{-2\phi_x\phi_y}}$; "
           "each connected cluster then flips sign with probability ½.")
    axs[0].imshow(phi, **FIELD)
    axs[0].set_title("BEFORE: the field φ", fontsize=13)
    rgb = np.full((L, L, 3), 0.93)
    for k, c in zip(big, CLUSTER_COLORS):
        rgb[labels == k] = [int(c[j:j + 2], 16) / 255 for j in (1, 3, 5)]
    axs[1].imshow(rgb)
    axs[1].set_title(f"the {len(big)} largest of {n} clusters", fontsize=13)
    handles = [plt.Rectangle((0, 0), 1, 1, color=c, label=f"{sizes[k]} sites, {'flipped' if sign[k] < 0 else 'kept'}")
               for k, c in zip(big, CLUSTER_COLORS)]
    axs[1].legend(handles=handles, fontsize=10, ncol=4, loc="upper center", bbox_to_anchor=(0.5, -0.01),
                  columnspacing=1.0, handlelength=1.2)
    axs[2].imshow(new, **FIELD)
    axs[2].set_title(f"AFTER: one step flips {np.mean(new != phi):.0%} of the lattice", fontsize=13)
    for a in axs:
        a.set(xticks=[], yticks=[])
    fig.text(0.02, 0.025, r"Field colour: $\phi_x$ from −2 (blue) to +2 (red).  Shown: a step in which the largest cluster "
             "flipped (probability ½).\nLocal Metropolis needs ~L² sweeps to turn a region this large around.",
             color=MUTED, fontsize=11)
    save(fig, "10_what_a_cluster_is")


# ---------------------------------------------------------------- 11: the result
def result():
    q = load_quotient()
    val = {k: (v[0, COLS.index("dse")], jk_err(v)[COLS.index("dse")]) for k, v in q.items()}
    assert abs(val[("cluster", 128)][0] - 0.1260) < 5e-5 and abs(val[("cluster", 128)][1] - 0.0010) < 5e-5
    met = sorted(L for s, L in val if s == "metropolis")
    clu = sorted(L for s, L in val if s == "cluster")
    print("[11] Delta_sigma_eff: " + ", ".join(f"{s[:3]} ({L},{2 * L}) {v:.4f}({e * 1e4:.0f})" for (s, L), (v, e) in
                                               sorted(val.items(), key=lambda kv: (kv[0][1], kv[0][0]))))
    fig, axs = plt.subplots(1, 2, figsize=(15, 6), sharey=True)
    fig.subplots_adjust(left=0.08, right=0.98, bottom=0.13, top=0.77, wspace=0.08)
    header(fig, r"With the cluster algorithm the measurement reaches the exact $\Delta_\sigma = 1/8$",
           r"$\Delta_\sigma^{\rm eff}$ from $\chi(2L)/\chi(L)$ at each pair's $U_4$ crossing; corrections shrink as L grows.  "
           "Error bars: jackknife.")
    for a, good in ((axs[0], False), (axs[1], True)):
        a.axhline(0.125, color=INK, ls="--", lw=1.3)
        a.text(6.3, 0.1265, r"exact $\Delta_\sigma = 1/8$ (2D Ising)", fontsize=11.5)
        a.errorbar(met, [val[("metropolis", L)][0] for L in met], yerr=[val[("metropolis", L)][1] for L in met],
                   color=MET, marker="o", ms=9, lw=0, elinewidth=2, capsize=0, mec=SURFACE, mew=1.5,
                   label="Metropolis pairs")
        if good:
            a.errorbar(clu, [val[("cluster", L)][0] for L in clu], yerr=[val[("cluster", L)][1] for L in clu],
                       color=CL, marker="s", ms=9, lw=0, elinewidth=2, capsize=0, mec=SURFACE, mew=1.5,
                       label="cluster pairs (reweighted)")
            v, e = val[("cluster", 128)]
            a.annotate(f"(128, 256): {v:.4f} ± {e:.4f}", xy=(128, v), xytext=(40, 0.112), fontsize=12,
                       arrowprops=dict(arrowstyle="->", color=MUTED))
        else:
            a.axvspan(20, 200, color=GRID, alpha=0.7, lw=0)
            a.text(62, 0.16, "out of reach:\nτ ∝ L², so (128, 256)\nwould take ~2 CPU-years\n(step 6d)", ha="center",
                   fontsize=12, color=MUTED)
        a.set(xscale="log", xlim=(6, 200), ylim=(0.105, 0.195), xlabel="L of the pair (L, 2L)")
        a.set_xticks([8, 16, 32, 64, 128], labels=["8", "16", "32", "64", "128"])
        a.minorticks_off()
        a.legend(fontsize=11, loc="upper right", bbox_to_anchor=(1, 0.9))
        a.grid(True, which="major", color=GRID, lw=0.8)
        tag(a, "AFTER" if good else "BEFORE", CL if good else MUTED)
    axs[0].set_ylabel(r"$\Delta_\sigma^{\rm eff}$")
    axs[0].set_title("Metropolis only (L ≤ 32): far from 1/8", fontsize=13)
    axs[1].set_title("+ cluster algorithm (L ≤ 256): converges onto 1/8", fontsize=13)
    save(fig, "11_result")


# ---------------------------------------------------------------- run
for src, dst in (("step_1c_metropolis_vs_action.gif", "02_metropolis_vs_action.gif"),
                 ("step_1c_metropolis_vs_action.png", "02_metropolis_vs_action.png"),
                 ("step_6d_critical_cost.png", "06_cost_at_critical_point.png")):
    shutil.copyfile(FIG / src, OUT / f"presentation_{dst}")
    print(f"    copied figures/{src} -> figures/presentation/presentation_{dst}")
for make in (acceptance_rule, global_flip, critical_point, critical_slowing_down, flow_training, flow_blind_spot,
             cluster_vs_metropolis, what_a_cluster_is, result):
    make()
print("All presentation checks passed.")
