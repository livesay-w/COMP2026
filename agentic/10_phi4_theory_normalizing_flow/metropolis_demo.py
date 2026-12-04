"""Step 1c: Metropolis spends time in each region of field space in proportion to e^(-S). Demonstrated on the 2x2 lattice,
where e^(-S)/Z can be integrated exactly on a grid. The chain is phi4.metropolis itself (checkerboard sweeps, no flip), so
this checks the production code, not a copy.

Field space is 4D (one axis per site). It is cut into NB^4 equal boxes of side h. For box b the exact probability is
    P_b = (1/Z) int_b e^(-S) d^4 phi,
from 3-point Gauss-Legendre per box and axis (exact for polynomials up to degree 5 per axis). Writing P_b = h^4 e^(-S_b) / Z
defines S_b, the action of box b (its e^(-S)-average turned back into an action). Metropolis should then spend a fraction
P_b of its sweeps in box b: log(time fraction) against S_b is a line of slope -1.

Checks:
  1. numpy action (a copy of phi4.action) vs phi4.local_action on L = 2, where each neighbour is counted twice by np.roll.
  2. The grid integral reproduces the exact free-theory log Z (lam = 0).
  3. Chain averages <phi^2>, <phi^4>, <M^2> and the fraction of time with M > 0 (exactly 1/2) match the exact values.
  4. Fitted slope of log(time fraction) vs S_b over well-visited boxes is -1.

Lattice units, L = 2.  Run: python -u metropolis_demo.py   (~3 min; writes runs/metropolis_demo.npz)
"""
from pathlib import Path

import numpy as np

from phi4 import exact_logZ, local_action, mean_err, metropolis, neighbor_sum

RUNS = Path(__file__).parent / "runs"
L, M2, LAM, STEP = 2, -5.0, 1.0, 1.5  # double well, minima at phi^2 = -m2 / (4 lam) = 1.25
N_SWEEPS, N_THERM = 1_000_000, 1_000
R, NB = 2.8, 14                       # boxes cover [-R, R]^4, side h = 0.4; the chain never leaves (asserted)


def action_np(phi, m2, lam):
    """numpy copy of phi4.action. phi: (..., L, L) -> (...)."""
    kinetic = 0.5 * sum((np.roll(phi, -1, axis=a) - phi) ** 2 for a in (-2, -1))
    return (kinetic + 0.5 * m2 * phi**2 + lam * phi**4).sum(axis=(-2, -1))


def gauss_legendre(R, nb):
    """3 Gauss-Legendre nodes per box for nb equal boxes on [-R, R]. Returns (edges, nodes (3 nb,), weights (3 nb,))."""
    x, w = np.polynomial.legendre.leggauss(3)
    edges = np.linspace(-R, R, nb + 1)
    h = edges[1] - edges[0]
    return edges, (edges[:-1, None] + h / 2 * (x + 1)).ravel(), np.tile(h / 2 * w, nb)


def exact_grid(m2, lam, R, nb):
    """e^(-S)/Z on the 4D Gauss-Legendre grid. Returns (log Z, node probabilities (n,n,n,n), configs (n,n,n,n,2,2)),
    axes in site order (0,0), (0,1), (1,0), (1,1)."""
    _, x, w = gauss_legendre(R, nb)
    phi = np.stack(np.meshgrid(x, x, x, x, indexing="ij"), axis=-1).reshape(*(len(x),) * 4, 2, 2)
    lw = np.log(w)
    logw = -action_np(phi, m2, lam) + lw[:, None, None, None] + lw[None, :, None, None] + lw[None, None, :, None] + lw

    logZ = np.log(np.exp(logw - logw.max()).sum()) + logw.max()
    return logZ, np.exp(logw - logZ), phi


def fine_marginals(m2, lam, logZ, R, nb, n_fine=161):
    """Exact marginal densities on a uniform grid u (for plotting): one site, and the neighbour pair (0,0), (0,1).
    The other sites are integrated on the Gauss-Legendre grid. Returns (u, site (n_fine,), pair (n_fine, n_fine))."""
    _, x, w = gauss_legendre(R, nb)
    u = np.linspace(-R, R, n_fine)
    lw = np.log(w)
    rest3 = np.stack(np.meshgrid(x, x, x, indexing="ij"), axis=-1).reshape(-1, 3)
    lw3 = (lw[:, None, None] + lw[None, :, None] + lw).ravel()
    rest2 = np.stack(np.meshgrid(x, x, indexing="ij"), axis=-1).reshape(-1, 2)
    lw2 = (lw[:, None] + lw).ravel()
    site, pair = np.empty(n_fine), np.empty((n_fine, n_fine))
    for i, a in enumerate(u):
        phi = np.c_[np.full(len(rest3), a), rest3].reshape(-1, 2, 2)
        site[i] = np.exp(-action_np(phi, m2, lam) + lw3 - logZ).sum()
        phi = np.empty((n_fine, len(rest2), 4))
        phi[..., 0], phi[..., 1], phi[..., 2:] = a, u[:, None], rest2
        pair[i] = np.exp(-action_np(phi.reshape(n_fine, -1, 2, 2), m2, lam) + lw2 - logZ).sum(axis=1)
    return u, site, pair


# [1] action vs local_action: a single-site change of the full action equals the change of local_action (L = 2, where
#     np.roll counts each of the 2 distinct neighbours twice, so neighbor_sum = 2 (phi_a + phi_b)).
rng = np.random.default_rng(0)
worst = 0.0
for _ in range(200):
    phi = rng.normal(size=(L, L))
    i, j = rng.integers(L, size=2)
    new = phi.copy()
    new[i, j] += rng.normal()
    d_full = action_np(new, M2, LAM) - action_np(phi, M2, LAM)
    nbr = neighbor_sum(phi)[i, j]
    d_local = local_action(new[i, j], nbr, M2, LAM) - local_action(phi[i, j], nbr, M2, LAM)
    worst = max(worst, abs(d_full - d_local))
print(f"[1] full-action change = local_action change for 200 random single-site moves (worst {worst:.1e})")
assert worst < 1e-12

# [2] Free theory (lam = 0, m2 = 1): S is Gaussian with eigenvalues m2 + khat^2, so log Z is known exactly.
logZ_free = exact_grid(1.0, 0.0, 6.0, 16)[0]
print(f"[2] free theory log Z: grid {logZ_free:.8f}, exact {exact_logZ(L, 1.0):.8f}")
assert abs(logZ_free - exact_logZ(L, 1.0)) < 1e-6

logZ, p, phi_nodes = exact_grid(M2, LAM, R, NB)
P_box = p.reshape(NB, 3, NB, 3, NB, 3, NB, 3).sum(axis=(1, 3, 5, 7))
h = 2 * R / NB
S_box = -np.log(P_box) + 4 * np.log(h) - logZ  # P_b = h^4 e^(-S_b) / Z
u, site_density, pair_density = fine_marginals(M2, LAM, logZ, R, NB)
du = u[1] - u[0]
norms = (np.trapezoid(site_density, dx=du), np.trapezoid(np.trapezoid(pair_density, dx=du), dx=du))
print(f"    fine-grid marginals integrate to {norms[0]:.6f} (one site), {norms[1]:.6f} (pair); must be 1")
assert np.allclose(norms, 1, atol=1e-4)
exact = {"<phi^2>": np.sum(p * (phi_nodes**2).mean(axis=(-2, -1))),
         "<phi^4>": np.sum(p * (phi_nodes**4).mean(axis=(-2, -1))),
         "<M^2>": np.sum(p * phi_nodes.mean(axis=(-2, -1)) ** 2)}
print(f"    exact at m2 = {M2}, lam = {LAM}: log Z = {logZ:.6f}, " + ", ".join(f"{k} = {v:.5f}" for k, v in exact.items()))

print(f"running {N_SWEEPS} sweeps of phi4.metropolis on L = {L} ...", flush=True)
configs, acc = metropolis(L, M2, LAM, N_SWEEPS, N_THERM, STEP, np.random.default_rng(1), flip=False)
assert np.abs(configs).max() < R, "the chain left the integration box"
flat = configs.reshape(N_SWEEPS, 4)
box = np.ravel_multi_index(tuple(((flat + R) // h).astype(int).T), (NB,) * 4)
M = flat.mean(axis=1)

# [3] Chain vs exact averages, errors inflated by sqrt(tau_int). M > 0 for exactly half the time (phi -> -phi symmetry):
#     with no global flip this needs the local updates to tunnel between the wells.
series = {"<phi^2>": (flat**2).mean(axis=1), "<phi^4>": (flat**4).mean(axis=1), "<M^2>": M**2, "frac M > 0": (M > 0) * 1.0}
exact["frac M > 0"] = 0.5
print(f"[3] acceptance {acc:.3f}")
for k, s in series.items():
    v, e = mean_err(s)
    z = (v - exact[k]) / e
    print(f"    {k:10s}: chain {v:.5f} ± {e:.5f}   exact {exact[k]:.5f}   z = {z:+.2f}")
    assert abs(z) < 3

# [4] log(time fraction) vs S_b over boxes visited >= 100 times: slope -1 (weighted by counts, Poisson weights).
counts = np.bincount(box, minlength=NB**4)
well = counts >= 100
A = np.stack([S_box.ravel()[well], np.ones(well.sum())], axis=1) * np.sqrt(counts[well])[:, None]
slope, icpt = np.linalg.lstsq(A, np.log(counts[well] / N_SWEEPS) * np.sqrt(counts[well]), rcond=None)[0]
print(f"[4] log(time fraction) vs S_b over {well.sum()} boxes: slope = {slope:.4f} (exact -1), "
      f"intercept = {icpt:.4f} (exact log(h^4 / Z) = {4 * np.log(h) - logZ:.4f})")
assert abs(slope + 1) < 0.02

np.savez(RUNS / "metropolis_demo.npz", configs=configs.astype(np.float32), box=box, S_box=S_box, P_box=P_box, u=u,
         pair_density=pair_density, site_density=site_density, logZ=logZ, h=h, R=R, NB=NB, m2=M2, lam=LAM, acc=acc)
print("saved runs/metropolis_demo.npz")
