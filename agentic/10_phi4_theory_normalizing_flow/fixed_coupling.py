"""Step 7h: Delta_sigma from chi(L) at fixed m2 (fixed-coupling finite-size scaling), a cross-check on the quotient method
whose corrections differ. Analysis only: reweights the existing cluster chains (quotient.CLUSTER_RUNS); no new chains.

At m2 = m2_c, chi = L^(2 - 2 Delta_sigma) (c + corrections), so Delta_sigma_eff(L) = 1 - 1/2 log2[chi(2L)/chi(L)] -> Delta_sigma.
Off criticality by delta = m2 - m2_c the scaling variable delta L^(1/nu) = delta L grows with L, so Delta_sigma_eff drifts
roughly linearly in L: toward 0 on the ordered side (m2 < m2_c, chi -> V <M^2> ~ L^2) and toward 1 on the disordered side
(chi -> const). The m2 where Delta_sigma_eff(L) stops drifting is m2_c, and its value there is Delta_sigma. Unlike the quotient
method this needs m2_c as input, so it is scanned over a window around the pair crossings (-3.8235, -3.8233 at the largest L).

Same reweighting (reweight.py), thinning and joint jackknife as quotient.py.
Lattice units, lam = 1.  Run: python -u fixed_coupling.py   (a few minutes; writes runs/fixed_coupling.npz)
"""
import numpy as np

from delta_sigma import N_BLOCKS, delta_sigma_eff, jk_err
from quotient import COLS, RUNS, fit_replicas, load_quotient, load_sources, reweighter_replica, thinned_blocks
from reweight import Reweighter, u4_chi

M2_FIXED = np.round(np.arange(-3.8250, -3.82199, 0.0005), 4)

cl = load_sources()["cluster"]
Ls = sorted(cl)
pairs = [(L, 2 * L) for L in Ls if 2 * L in cl]
q = load_quotient()
blocks = {L: thinned_blocks(cl[L][1], cl[L][2]) for L in Ls}
f_full = {L: Reweighter([np.concatenate(eb) for eb in blocks[L][1]], cl[L][0]).f for L in Ls}

chi = np.empty((N_BLOCKS + 1, len(Ls), len(M2_FIXED)))  # chi(L, m2) per jackknife replica
check = np.empty((N_BLOCKS + 1, len(pairs)))            # Delta_sigma_eff at quotient.py's own crossing, per replica
for r in range(N_BLOCKS + 1):
    rw = {L: reweighter_replica(cl[L][0], *blocks[L], r, f_full[L]) for L in Ls}
    for i, L in enumerate(Ls):
        chi[r, i] = [u4_chi(rw[L][0], rw[L][1], L, m2)[1] for m2 in M2_FIXED]
    for j, (LA, LB) in enumerate(pairs):
        m2x = q[("cluster", LA)][r, COLS.index("m2_x")]
        check[r, j] = delta_sigma_eff(u4_chi(rw[LA][0], rw[LA][1], LA, m2x)[1], u4_chi(rw[LB][0], rw[LB][1], LB, m2x)[1])
    print(f"  replica {r}/{N_BLOCKS} done", flush=True)

# [1] Wiring check: evaluated at quotient.py's crossing m2_x of each pair (every replica its own m2_x), this code must give
#     quotient.py's Delta_sigma_eff in every replica, so the same reweighting, thinning and jackknife are in use here.
ref = np.stack([q[("cluster", LA)][:, COLS.index("dse")] for LA, _ in pairs], axis=1)
worst = np.max(np.abs(check - ref))
print(f"[1] Delta_sigma_eff at each pair's own crossing, all {N_BLOCKS + 1} replicas, equals quotient.py (worst {worst:.1e})")
assert worst < 1e-8

idx = {L: i for i, L in enumerate(Ls)}
dse = np.stack([delta_sigma_eff(chi[:, idx[LA]], chi[:, idx[LB]]) for LA, LB in pairs], axis=1)  # (reps, pairs, m2)
err = jk_err(dse)
print("\nDelta_sigma_eff(L) at fixed m2 (cluster chains, reweighted)")
print("   m2      " + "".join(f"  ({LA},{LB})        " for LA, LB in pairs) + "  omega = 7/4 fit, all 4 pairs")
for k, m2 in enumerate(M2_FIXED):
    reps, chi2, dof = fit_replicas(dse[:, :, k], [LA for LA, _ in pairs], 1.75)
    e = jk_err(reps)[0]
    print(f"  {m2:.4f}  " + "".join(f"  {dse[0, j, k]:.4f} ± {err[j, k]:.4f}" for j in range(len(pairs)))
          + f"   {reps[0, 0]:.4f} ± {e:.4f} (z = {(reps[0, 0] - 0.125) / e:+.1f}), chi2/dof = {chi2:.1f}/{dof}")

np.savez(RUNS / "fixed_coupling.npz", Ls=Ls, m2=M2_FIXED, chi=chi, dse=dse)
print("saved runs/fixed_coupling.npz")
