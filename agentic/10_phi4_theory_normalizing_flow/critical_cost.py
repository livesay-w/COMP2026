"""Step 6d: what one independent sample costs near the critical point, for local Metropolis and the methods that cut it.

Cost per independent sample = tau_int(M^2) x CPU seconds per update  (tau = 1 for independent samples, phi4.tau_int).
  * tau_int(M^2) comes from the chains already on disk: Metropolis 6a/6b (scan_coarse, scan_fine), cluster 7d/7f
    (cluster_prod, cluster_prod256), flow 5/6c (sym_samples, crit_sym_samples). M^2 is the slow mode behind U4 and chi.
    The 6a/6b chains used the global flip; it leaves M^2 unchanged, so tau(M^2) is that of local Metropolis.
  * Seconds per update are measured here on one core (torch.set_num_threads(1)), because the run logs hold wall times
    of parallel workers competing for cores. Update = one checkerboard sweep (Metropolis), one sweep + one SW step
    (cluster), one proposal (flow: sample + log q_sym + action).
  * Two short new flow chains (100k proposals each) at m2 = -2.6, -3.2, L = 8, from the 6c warm-start stages, so the flow
    has points across the m2 range like the scans do.

Reweighting does not change the cost per sample; it changes how many samples a given error on Delta_sigma_eff needs.
Its factor is (error with linear interpolation / error with reweighting)^2 on the same chains (runs/quotient.npz).

Checks:
  1. tau_int(M^2) reproduces values recorded earlier: 219 sweeps (6a, L = 16 peak), ~26 updates (7f, L = 256).
  2. The single-core cluster time at L = 256 agrees with the 15 ms measured in 7f (cluster_scan.py), within 30%.
  3. Metropolis tau(M^2) near m2_c grows as L^z with z between 1.8 and 2.6 (local updates in the 2D Ising class:
     z ~ 2.17), from the mean over the 5 grid points nearest m2_c because single-point tau is noisy (~20%); cluster
     tau stays within a factor 2. (6b's "~L^2.5" came from the noisy per-L maxima, which are biased upward.)

Lattice units, lam = 1.  Run (Python311, torch): python -u critical_cost.py   (~2 min; writes runs/critical_cost.npz)
"""
import time
from pathlib import Path

import numpy as np
import torch

from cluster import update
from cluster_scan import load
from critical import Z2Symmetrized, flow_m_logw, stage_file, transfer
from delta_sigma import jk_err
from flow_mcmc import independence_metropolis
from phi4 import checkerboard_np, sweep_once, tau_int
from quotient import COLS, load_quotient

RUNS = Path(__file__).parent / "runs"
LAM, STEP, M2_C = 1.0, 1.5, -3.8234  # m2_c: converged pair crossings of 7f
torch.set_num_threads(1)


def seconds_per_call(fn, min_seconds=3.0):
    fn()  # warm-up
    n, t0 = 0, time.perf_counter()
    while time.perf_counter() - t0 < min_seconds:
        fn()
        n += 1
    return (time.perf_counter() - t0) / n


def bench_local(L, cluster):
    rng = np.random.default_rng(0)
    state = [rng.normal(size=(L, L))]
    masks = [checkerboard_np(L, 0), checkerboard_np(L, 1)]

    def one():
        if cluster:
            state[0], _ = update(state[0], masks, M2_C, LAM, STEP, rng)
        else:
            state[0], _ = sweep_once(state[0], masks, M2_C, LAM, STEP, rng, flip=False)
    return seconds_per_call(one)


def flow_chain_M(L, m2, n, seed):
    """M along an independence-Metropolis chain of n proposals from the 6c stage flow trained at (L, m2)."""
    proposal = Z2Symmetrized(transfer(torch.load(stage_file(L, m2))["state_dict"], L))
    torch.manual_seed(seed)
    M, logw = flow_m_logw(proposal, n, m2, LAM)
    idx, _ = independence_metropolis(logw, np.random.default_rng(seed))
    return M[idx]


def taus(M):
    return np.array([tau_int(m.astype(np.float64) ** 2) for m in M])


out = {}
# ---- seconds per update, one core
L_MET, L_CL, L_FLOW = (8, 16, 32, 64, 128, 256), (16, 32, 64, 128, 256), (8, 16)
out["t_met"] = np.array([bench_local(L, cluster=False) for L in L_MET])
out["t_cl"] = np.array([bench_local(L, cluster=True) for L in L_CL])
flows = {L: Z2Symmetrized(transfer(torch.load(stage_file(L, -3.80))["state_dict"], L)) for L in L_FLOW}
with torch.no_grad():
    out["t_flow"] = np.array([seconds_per_call(lambda: flow_m_logw(flows[L], 1000, M2_C, LAM)) / 1000 for L in L_FLOW])
out["L_met"], out["L_cl"], out["L_flow"] = np.array(L_MET), np.array(L_CL), np.array(L_FLOW)
for name, Ls, t in (("Metropolis sweep", L_MET, out["t_met"]), ("cluster update", L_CL, out["t_cl"]),
                    ("flow proposal", L_FLOW, out["t_flow"])):
    print(f"{name:17s}: " + "  ".join(f"L={L}: {s * 1e3:.3f} ms" for L, s in zip(Ls, t)), flush=True)

# ---- tau_int(M^2) along m2 for every chain on disk
for name in ("coarse", "fine"):
    d = np.load(RUNS / f"scan_{name}.npz")
    out[f"met_{name}_m2"] = d["m2"]
    for L in d["Ls"]:
        out[f"met_{name}_tau_{L}"] = taus(d[f"M_{L}"])
for name in ("prod", "prod256"):
    for L, (g, M, _) in load(name).items():
        out[f"cl_m2_{L}"], out[f"cl_tau_{L}"] = g, taus(M)
sym = np.load(RUNS / "sym_samples.npz")
flow_pts = [(float(sym["m2"]), tau_int(sym["flow_phi"][sym["idx"]].mean(axis=(1, 2)).astype(np.float64) ** 2))]
for i, m2 in enumerate((-2.6, -3.2)):
    flow_pts.append((m2, tau_int(flow_chain_M(8, m2, 100_000, 30 + i) ** 2)))
for L in L_FLOW:
    c = np.load(RUNS / f"crit_sym_samples_L{L}_N500000.npz")
    tau = tau_int(c["M"][c["idx"]] ** 2)
    if L == 8:
        flow_pts.append((float(c["m2"]), tau))
    else:
        out["flow_tau_L16"] = tau  # biased chain (coverage hole, step 6c): its tau is not a valid cost
out["flow_m2_L8"], out["flow_tau_L8"] = np.array(flow_pts).T
print("flow L=8 tau_int(M^2) in proposals: " + "  ".join(f"m2={m:+.2f}: {t:.1f}" for m, t in flow_pts))

# [1] Reproduces earlier values (same data, same estimator).
peak16 = out["met_coarse_tau_16"].max()
tau256 = out["cl_tau_256"].max()
print(f"[1] Metropolis L=16 peak tau = {peak16:.0f} sweeps (6a: 219);  cluster L=256 max tau = {tau256:.1f} updates (7f: 26)")
assert abs(peak16 / 219 - 1) < 0.05 and abs(tau256 / 26 - 1) < 0.15

# [2] Single-core cluster time at L = 256 vs the 15 ms measured for 7f.
t256 = out["t_cl"][-1]
print(f"[2] cluster update at L=256: {t256 * 1e3:.1f} ms on one core (7f: 15 ms alone, 40 ms with 8 chains in parallel)")
assert abs(t256 / 0.015 - 1) < 0.3

# [3] Dynamic exponents: Metropolis tau averaged over the 5 6b grid points nearest m2_c; cluster at each L's nearest point.
fine_m2 = out["met_fine_m2"]
near = np.sort(np.argsort(np.abs(fine_m2 - M2_C))[:5])
L_fine = np.array([8, 12, 16, 24, 32])
tau_met_c = np.array([out[f"met_fine_tau_{L}"][near].mean() for L in L_fine])
z, logA = np.polyfit(np.log(L_fine), np.log(tau_met_c), 1)
tau_cl_c = np.array([out[f"cl_tau_{L}"][np.argmin(np.abs(out[f"cl_m2_{L}"] - M2_C))] for L in L_CL])
print(f"[3] m2 = {fine_m2[near[0]]:.3f} ... {fine_m2[near[-1]]:.3f}: Metropolis tau = " + ", ".join(f"{t:.0f}" for t in tau_met_c)
      + f" for L = 8..32  ->  tau ~ L^{z:.2f};   cluster tau = " + ", ".join(f"{t:.1f}" for t in tau_cl_c) + " for L = 16..256")
assert 1.8 < z < 2.6 and tau_cl_c.max() / tau_cl_c.min() < 2
out.update(z=z, logA=logA, tau_met_c=tau_met_c, L_fine=L_fine, tau_cl_c=tau_cl_c, m2_c=M2_C)

# ---- reweighting factor and the cost of the 7f dataset (chains at L = 128 and 256, pair (128,256))
q = load_quotient()[("cluster", 128)]
rw_factor = (jk_err(q[:, COLS.index("dse_lin")]) / jk_err(q[:, COLS.index("dse")])) ** 2
updates = {128: 9 * (150_000 + 2_000), 256: 8 * (200_000 + 3_000)}  # cluster_scan.py "prod" (L = 128) and "prod256"
t_cl = dict(zip(L_CL, out["t_cl"]))
t_met = dict(zip(L_MET, out["t_met"]))
tau_cl = dict(zip(L_CL, tau_cl_c))
tau_met = {L: np.exp(logA) * L**z for L in (128, 256)}  # extrapolated: no Metropolis chains this large
cpu = {"cluster + reweighting": sum(n * t_cl[L] for L, n in updates.items())}
cpu["cluster, linear interpolation"] = cpu["cluster + reweighting"] * rw_factor
cpu["Metropolis + reweighting"] = sum(n * tau_met[L] / tau_cl[L] * t_met[L] for L, n in updates.items())
cpu["Metropolis, linear interpolation"] = cpu["Metropolis + reweighting"] * rw_factor
print(f"reweighting factor at (128,256): {rw_factor:.2f} (error ratio linear / reweighted, squared)")
print("CPU time (one core) for the 7f data, Delta_sigma_eff(128,256) to ± 0.0010:")
for k, v in cpu.items():
    print(f"    {k:33s} {v / 3600:12.1f} h  ({v / 86400 / 365:.2g} years)")
out["ladder_labels"], out["ladder_seconds"] = np.array(list(cpu)), np.array(list(cpu.values()))
out["rw_factor"] = rw_factor
np.savez(RUNS / "critical_cost.npz", **out)
print("saved runs/critical_cost.npz")
