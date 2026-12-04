"""Step 6c, attempt 4 checks: forward-KL flow at L = 16, m2 = -3.80, against the 6b Metropolis chain (grid index 6).
Attempt 3 (reverse KL only, runs/crit_sym_samples_L16_N500000.npz) is shown alongside for comparison.

[0] The cluster training configurations reproduce Metropolis U4 and chi (so the data really are draws from p).
[1] Flow MCMC reproduces Metropolis U4 and chi (|z| < 3). Attempt 3 failed this at z = +4.5.
[2] Each jackknife block spans >= 10 tau_int(M^2).
[3] Coverage: the fraction of samples with |M| < 0.26 (where attempt 3 had no proposals) matches Metropolis.
[4] Stability: U4 from the first 100k, 200k, 500k proposals (reported). Attempt 3 drifted 0.644 -> 0.624.
[5] Overfitting: the held-out forward-KL loss falls (since step 0) within 1 nat of the training-subset loss.

Run after: python critical_fkl.py
"""
from pathlib import Path

import numpy as np
import torch

from critical import samples_file
from critical_fkl import CONFIGS_FILE, FLOW_FILE, SAMPLES_FILE
from phi4 import mean_err, tau_int
from scan import binder_chi
from train import ess

RUNS = Path(__file__).parent / "runs"
L, N_BLOCKS, M_HOLE = 16, 50, 0.26

scan = np.load(RUNS / "scan_fine.npz")
i_c = 6
assert np.isclose(scan["m2"][i_c], -3.80) and scan["lam"] == 1.0
M_met = scan[f"M_{L}"][i_c].astype(np.float64)
U4_met, chi_met = binder_chi(M_met, L)


def z(est, ref):
    return (est[0] - ref[0]) / np.hypot(est[1], ref[1])


def octile_share(M, logw):
    """Share of the normalised importance weight carried by the lowest-|M| eighth of proposals (1/8 if q = p)."""
    w = np.exp(logw - logw.max())
    low = np.abs(M) < np.quantile(np.abs(M), 1 / 8)
    return w[low].sum() / w.sum()


print(f"Metropolis 6b, L = {L}, m2 = -3.80:  U4 {U4_met[0]:.4f} ± {U4_met[1]:.4f}   chi {chi_met[0]:.3f} ± {chi_met[1]:.3f}")

# [0] training data
M_cfg = np.load(CONFIGS_FILE)["phi"].mean(axis=(1, 2))
U4_cfg, chi_cfg = binder_chi(M_cfg, L)
print(f"[0] cluster configs ({len(M_cfg)}): U4 {U4_cfg[0]:.4f} ± {U4_cfg[1]:.4f} (z {z(U4_cfg, U4_met):+.1f})   "
      f"chi {chi_cfg[0]:.3f} ± {chi_cfg[1]:.3f} (z {z(chi_cfg, chi_met):+.1f})")
assert abs(z(U4_cfg, U4_met)) < 3 and abs(z(chi_cfg, chi_met)) < 3

frac_met = mean_err((np.abs(M_met) < M_HOLE).astype(float))
results = {}
for name, path in (("attempt 3 (reverse KL)", samples_file(L)), ("attempt 4 (+ forward KL)", SAMPLES_FILE)):
    d = np.load(path)
    assert np.isclose(d["m2"], -3.80) and int(d["L"]) == L
    M_raw, logw, idx = d["M"], d["logw"], d["idx"]
    M_flow = M_raw[idx]
    U4, chi = binder_chi(M_flow, L)
    tau = tau_int(M_flow**2)
    in_hole = np.abs(M_flow) < M_HOLE
    # No sample at all in the hole (attempt 3): the fraction is exactly 0 and tau_int of a constant series is undefined.
    frac = mean_err(in_hole.astype(float)) if in_hole.any() else (0.0, 0.0)
    prefix = [binder_chi(M_raw[idx[:n]], L)[0][0] for n in (100_000, 200_000, len(idx))]
    results[name] = dict(U4=U4, chi=chi, tau=tau, frac=frac)
    print(f"--- {name}: acceptance {d['accepted'][1:].mean():.3f}, ESS {ess(torch.from_numpy(logw)):.3f}, "
          f"min |M| of proposals {np.abs(M_raw).min():.3f}, lowest-|M| octile weight {octile_share(M_raw, logw):.3f} "
          f"(1/8 = 0.125)")
    print(f"    [1] U4 {U4[0]:.4f} ± {U4[1]:.4f} (z {z(U4, U4_met):+.1f})   chi {chi[0]:.3f} ± {chi[1]:.3f} "
          f"(z {z(chi, chi_met):+.1f})")
    print(f"    [2] tau_int(M^2) {tau:.1f} proposals -> {len(M_flow) / N_BLOCKS / tau:.0f} tau per block")
    print(f"    [3] P(|M| < {M_HOLE}): flow MCMC {frac[0]:.4f} ± {frac[1]:.4f}   Metropolis {frac_met[0]:.4f} ± "
          f"{frac_met[1]:.4f}   (z {z(frac, frac_met):+.1f})")
    print(f"    [4] U4 from the first 100k / 200k / 500k proposals: {prefix[0]:.4f} / {prefix[1]:.4f} / {prefix[2]:.4f}")

# [5] The two 600-config subsets differ by ~2 nats even before training (different stretches of the cluster chain),
#     so compare how much each loss fell since step 0: overfitting = the training subset improving more than held out.
h = torch.load(FLOW_FILE)["history"]
d_train, d_test = h["fwd_train"][-1] - h["fwd_train"][0], h["fwd_test"][-1] - h["fwd_test"][0]
gap = d_test - d_train
print(f"[5] forward-KL loss change since step 0: train subset {d_train:+.3f}, held out {d_test:+.3f} nats "
      f"(held out lags by {gap:+.3f})")

new = results["attempt 4 (+ forward KL)"]
assert abs(z(new["U4"], U4_met)) < 3 and abs(z(new["chi"], chi_met)) < 3, "[1] flow MCMC disagrees with Metropolis"
assert len(np.load(SAMPLES_FILE)["idx"]) / N_BLOCKS / new["tau"] >= 10, "[2] blocks shorter than 10 tau"
assert abs(z(new["frac"], frac_met)) < 3, "[3] |M| ~ 0 coverage differs from Metropolis"
assert abs(gap) < 1.0, "[5] held-out forward loss differs from training: overfitting"
print("All attempt-4 checks passed.")
