"""Step 6c, attempt 4, longer run: 2M proposals from the forward-KL flow at L = 16, m2 = -3.80 (no retraining).

Attempt 4 passed at 500k proposals only marginally (U4 z = +1.5, chi z = +2.0, both high; U4 drifting; 11 tau per block).
Question: is the flow unbiased at L = 16, or slightly biased? A precise answer needs a precise reference, so besides the
6b Metropolis chain (U4 ± 0.0043) this uses the 7d production cluster chain at the same couplings (300k updates). That
chain is independent of the flow's training data (a separate cluster chain, seed 40, critical_fkl.py).

[0] The first 500k proposals and chain steps equal the 500k run exactly (same seeds), so this run extends it.
[1] The two references agree with each other; they are then combined (inverse-variance weights).
[2] Flow MCMC (2M) vs the combined reference: U4 and chi within 3 sigma.
[3] Each jackknife block spans >= 10 tau_int(M^2).
[4] Reported: U4 and chi at 500k / 1M / 2M proposals, with z vs the combined reference. A real bias shows as z staying
    near the same value while the errors shrink; noise shows as z wandering toward 0.

Run after: python -u critical_fkl.py 2000000
"""
import numpy as np

from cluster_scan import load
from critical_fkl import fkl_samples_file
from phi4 import tau_int
from scan import binder_chi

L, N_BLOCKS, N_SHORT, N_LONG = 16, 50, 500_000, 2_000_000

fine = np.load("runs/scan_fine.npz")
i = int(np.flatnonzero(np.isclose(fine["m2"], -3.80))[0])
M_met = fine[f"M_{L}"][i].astype(np.float64)
grid, M_cl_all, _ = load("prod")[L]
j = int(np.flatnonzero(np.isclose(grid, -3.80))[0])
M_cl = M_cl_all[j]


def z(a, b):
    return (a[0] - b[0]) / np.hypot(a[1], b[1])


def combine(a, b):
    w = np.array([a[1], b[1]]) ** -2.0
    return (w @ [a[0], b[0]] / w.sum(), w.sum() ** -0.5)


# [0]
short, long = np.load(fkl_samples_file(N_SHORT)), np.load(fkl_samples_file(N_LONG))
same = all(np.array_equal(short[k], long[k][:N_SHORT]) for k in ("M", "logw", "idx", "accepted"))
print(f"[0] first {N_SHORT} proposals and chain steps identical to the 500k run: {same}")
assert same

# [1]
ref = {}
for k, name in enumerate(("U4", "chi")):
    met, cl = binder_chi(M_met, L)[k], binder_chi(M_cl, L)[k]
    ref[name] = combine(met, cl)
    print(f"[1] {name:3s}: Metropolis 6b {met[0]:.4f} ± {met[1]:.4f}   cluster 7d {cl[0]:.4f} ± {cl[1]:.4f}   "
          f"(z {z(met, cl):+.1f})   combined {ref[name][0]:.4f} ± {ref[name][1]:.4f}")
    assert abs(z(met, cl)) < 3

# [2], [3], [4]
M_flow = long["M"][long["idx"]]
print(f"    acceptance {long['accepted'][1:].mean():.3f}, min |M| of {N_LONG} proposals {np.abs(long['M']).min():.3f}")
for n in (N_SHORT, 1_000_000, N_LONG):
    est = binder_chi(M_flow[:n], L)
    print(f"[4] first {n:>9,d}: U4 {est[0][0]:.4f} ± {est[0][1]:.4f} (z {z(est[0], ref['U4']):+.1f})   "
          f"chi {est[1][0]:.3f} ± {est[1][1]:.3f} (z {z(est[1], ref['chi']):+.1f})")

tau = tau_int(M_flow**2)
per_block = len(M_flow) / N_BLOCKS / tau
print(f"[3] tau_int(M^2) {tau:.0f} proposals -> {per_block:.0f} tau per block (need >= 10)")
assert per_block >= 10
U4, chi = binder_chi(M_flow, L)
print(f"[2] 2M: U4 z {z(U4, ref['U4']):+.1f}, chi z {z(chi, ref['chi']):+.1f} vs the combined reference")
assert abs(z(U4, ref["U4"])) < 3 and abs(z(chi, ref["chi"])) < 3
print("All long-run checks passed.")
