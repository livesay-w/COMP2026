"""Step 7g: how much the extrapolated Delta_sigma depends on the assumed corrections to scaling.
Analysis only: reads runs/quotient.npz (written by quotient.py); no new chains.

Fits Delta_sigma_eff(L) = Delta_sigma + sum_i a_i L^(-omega_i) to the quotient-method pairs, as quotient.fit_replicas does:
weighted least squares with the jackknife errors as weights, every jackknife replica refitted, and a correlated chi^2 from
the jackknife covariance (pairs that share an L, e.g. (16,32) and (32,64), are correlated).
  1. L_min scan at omega = 7/4.
  2. Free omega: chi^2(omega) profile and Delta_sigma(omega), for the cluster pairs (L >= 16) and for all pairs.
  3. Two correction terms, omega = 7/4 and 2.

Lattice units, lam = 1.  Run: python fit_study.py   (seconds)
"""
import numpy as np

from delta_sigma import jk_err
from quotient import COLS, fit_replicas, load_quotient

OMEGA_GRID = np.round(np.arange(0.25, 4.0001, 0.01), 2)


def fit_multi(Ls, reps, omegas):
    """Fit every replica to Delta_sigma + sum_i a_i L^(-omega_i), weights fixed from the full jackknife errors.
    reps: (n_blocks + 1, n_pairs), row 0 the full estimate. Returns (parameter replicas, correlated chi^2, dof)."""
    Ls = np.asarray(Ls, dtype=float)
    err = jk_err(reps)
    A = np.stack([np.ones_like(Ls)] + [Ls**-w for w in omegas], axis=1)
    par = np.array([np.linalg.lstsq(A / err[:, None], row / err, rcond=None)[0] for row in reps])
    res = reps[0] - A @ par[0]
    loo = reps[1:]
    cov = (len(loo) - 1) * np.cov(loo.T, bias=True)
    return par, float(res @ np.linalg.solve(cov, res)), len(Ls) - A.shape[1]


def profile(Ls, reps):
    """Single-correction fit at every omega of OMEGA_GRID. Returns (Delta_sigma, its jackknife error, chi^2) per omega."""
    out = []
    for w in OMEGA_GRID:
        par, chi2, _ = fit_multi(Ls, reps, [w])
        out.append((par[0, 0], jk_err(par)[0], chi2))
    return np.array(out)


def report_profile(label, Ls, reps):
    p = profile(Ls, reps)
    i = int(np.argmin(p[:, 2]))
    band = OMEGA_GRID[p[:, 2] <= p[i, 2] + 1]
    in_band = p[p[:, 2] <= p[i, 2] + 1]
    print(f"  {label}: best omega = {OMEGA_GRID[i]:.2f}  (chi^2 + 1 band {band.min():.2f} ... {band.max():.2f}),  "
          f"chi2 = {p[i, 2]:.2f}/{len(Ls) - 3}")
    print(f"     Delta_sigma at best omega = {p[i, 0]:.4f} ± {p[i, 1]:.4f}  (z = {(p[i, 0] - 0.125) / p[i, 1]:+.1f});  "
          f"over the band: {in_band[:, 0].min():.4f} ... {in_band[:, 0].max():.4f}")
    for w in (0.5, 1.0, 1.25, 1.5, 1.75, 2.0, 2.5, 3.0, 4.0):
        j = int(np.flatnonzero(OMEGA_GRID == w)[0])
        print(f"       omega = {w:4.2f}: Delta_sigma = {p[j, 0]:.4f} ± {p[j, 1]:.4f}   chi2 = {p[j, 2]:6.2f}")
    return OMEGA_GRID[i], p[i]


q = load_quotient()
keys = [("metropolis", 8), ("metropolis", 12)] + sorted(k for k in q if k[0] == "cluster")  # = quotient.fit_set
Ls = np.array([L for _, L in keys])
dse = np.stack([q[k][:, COLS.index("dse")] for k in keys], axis=1)
print("pairs used: " + ", ".join(f"{s[:3]} ({L},{2 * L}) {v:.4f}" for (s, L), v in zip(keys, dse[0])))

# [1] Code check: the one-term fit here equals quotient.fit_replicas (the fits quotient.py reported), to rounding.
for Lmin in (8, 16):
    m = Ls >= Lmin
    a, chi_a, _ = fit_multi(Ls[m], dse[:, m], [1.75])
    b, chi_b, _ = fit_replicas(dse[:, m], Ls[m], 1.75)
    assert np.allclose(a, b, atol=1e-12) and abs(chi_a - chi_b) < 1e-9
    print(f"[1] L >= {Lmin:2d}, omega = 7/4: Delta_sigma = {a[0, 0]:.4f} ± {jk_err(a)[0]:.4f}, chi2 = {chi_a:.1f}"
          f"  -- equals quotient.fit_replicas")

# [2] Method check: synthetic Delta_sigma_eff = 1/8 + 0.9 L^(-1.3) carrying the real jackknife fluctuations (each replica
#     shifted by the same synthetic value), so the error structure is the real one. The free-omega profile must find
#     omega = 1.3 and Delta_sigma = 1/8 with chi^2 = 0.
m = Ls >= 16
synth = dse[:, m] - dse[0, m] + (0.125 + 0.9 * Ls[m] ** -1.3)
p = profile(Ls[m], synth)
i = int(np.argmin(p[:, 2]))
assert OMEGA_GRID[i] == 1.3 and abs(p[i, 0] - 0.125) < 1e-10 and p[i, 2] < 1e-12
print(f"[2] synthetic 1/8 + 0.9 L^-1.3 on the cluster pairs: profile finds omega = {OMEGA_GRID[i]:.2f}, "
      f"Delta_sigma = {p[i, 0]:.6f}, chi2 = {p[i, 2]:.1e}")

print("\n1. L_min scan, omega = 7/4")
for Lmin in (8, 12, 16, 32):
    m = Ls >= Lmin
    par, chi2, dof = fit_multi(Ls[m], dse[:, m], [1.75])
    e = jk_err(par)[0]
    print(f"  L >= {Lmin:2d} ({m.sum()} pairs): Delta_sigma = {par[0, 0]:.4f} ± {e:.4f}   z = {(par[0, 0] - 0.125) / e:+.1f}"
          f"   chi2/dof = {chi2:.1f}/{dof}")

print("\n2. Free omega (one correction term)")
report_profile("cluster pairs, L >= 16", Ls[Ls >= 16], dse[:, Ls >= 16])
report_profile("all pairs, L >= 8     ", Ls, dse)

print("\n3. Two correction terms, omega = 7/4 and 2")
for Lmin in (8, 16):
    m = Ls >= Lmin
    par, chi2, dof = fit_multi(Ls[m], dse[:, m], [1.75, 2.0])
    e = jk_err(par)
    print(f"  L >= {Lmin:2d}: Delta_sigma = {par[0, 0]:.4f} ± {e[0]:.4f}   a = {par[0, 1]:+.1f} ± {e[1]:.1f}, "
          f"b = {par[0, 2]:+.1f} ± {e[2]:.1f}   chi2/dof = {chi2:.1f}/{dof}")
