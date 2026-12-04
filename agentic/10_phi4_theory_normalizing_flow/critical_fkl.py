"""Step 6c, attempt 4: close the M ~ 0 coverage hole at L = 16 with forward-KL (mass-covering) training.

Reverse KL, E_q[log q + S], only looks at configurations q itself draws, so it never penalises q for missing
part of p. The attempt-3 flow proposes no |M| < 0.26 at L = 16, and U4 comes out biased (z = +4.5). Forward KL,
E_p[-log q_sym], averages over configurations drawn from p, so it is large exactly where q misses p.
Loss = reverse KL + forward KL. Each is minimised by q = p, so their sum is too.

Training data: embedded-Ising cluster chain (cluster.py, step 7d) at the same couplings. One configuration is kept
every 10 updates (tau_int(M^2) ~ 20 updates at L = 16). The cluster algorithm is exact, so these are draws from p.
5400 train / 600 held out; the held-out forward-KL loss is there to catch overfitting.

Lattice units (a = 1), lam = 1, m2 = -3.80 (6b grid index 6; compared with Metropolis in check_critical_fkl.py).
Warm start: runs/crit_sym_L16_m-3.80.pt, the attempt 2/3 flow. Same architecture, batch and learning rate.
Each stage is saved and skipped when rerun.

Run (Python311): python -u critical_fkl.py > runs/critical_fkl.log
       longer chain from the same flow: python -u critical_fkl.py 2000000 > runs/critical_fkl_N2000000.log
"""
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch

from cluster import update
from critical import BATCH, LAM, LR, M2_C, N_SAMPLES, Z2Symmetrized, flow_m_logw, stage_file, transfer
from flow_mcmc import independence_metropolis
from phi4 import action, checkerboard_np
from train import ess

RUNS = Path(__file__).parent / "runs"
L = 16
N_CONFIGS, EVERY, N_THERM, STEP = 6000, 10, 2000, 1.5  # STEP: Metropolis proposal width, as in cluster_scan.py
N_TRAIN = 5400
N_STEPS, LOG_EVERY = 3000, 250

CONFIGS_FILE = RUNS / "crit_fkl_configs_L16.npz"
FLOW_FILE = RUNS / "crit_fkl_L16_m-3.80.pt"
def fkl_samples_file(n):
    return RUNS / f"crit_fkl_samples_L16_N{n}.npz"


SAMPLES_FILE = fkl_samples_file(N_SAMPLES)


def cluster_configs(rng):
    """N_CONFIGS configurations from the cluster chain, one every EVERY updates after N_THERM."""
    phi = rng.normal(size=(L, L))
    masks = [checkerboard_np(L, 0), checkerboard_np(L, 1)]
    for _ in range(N_THERM):
        phi, _ = update(phi, masks, M2_C, LAM, STEP, rng)
    out = np.empty((N_CONFIGS, L, L))
    for k in range(N_CONFIGS):
        for _ in range(EVERY):
            phi, _ = update(phi, masks, M2_C, LAM, STEP, rng)
        out[k] = phi
    return out


def log_q_sym(flow, phi):
    """log q_sym(phi) = log [q(phi) + q(-phi)] / 2, the density of Z2Symmetrized(flow), by running the flow backwards."""
    return torch.logaddexp(flow.log_prob(phi), flow.log_prob(-phi)) - math.log(2)


def train_fkl(flow, data_train, data_test):
    """Adam on reverse KL (fresh flow samples) + forward KL (a random batch of stored configurations).
    Logged every LOG_EVERY steps: both losses, the forward loss on a fixed 600-config train subset and on the
    held-out set, and the ESS of the reverse batch."""
    proposal = Z2Symmetrized(flow)
    opt = torch.optim.Adam(flow.parameters(), lr=LR)
    history = {k: [] for k in ("step", "reverse", "forward", "fwd_train", "fwd_test", "ess")}
    t0 = time.time()
    for step in range(N_STEPS + 1):
        phi, log_q = proposal.sample(BATCH)
        logw = -action(phi, M2_C, LAM) - log_q
        reverse = (-logw).mean()
        forward = -log_q_sym(flow, data_train[torch.randint(len(data_train), (BATCH,))]).mean()
        if step % LOG_EVERY == 0:
            with torch.no_grad():
                fwd_train = -log_q_sym(flow, data_train[:len(data_test)]).mean().item()
                fwd_test = -log_q_sym(flow, data_test).mean().item()
            row = dict(step=step, reverse=reverse.item(), forward=forward.item(), fwd_train=fwd_train,
                       fwd_test=fwd_test, ess=ess(logw.detach()))
            for k, v in row.items():
                history[k].append(v)
            print(f"step {step:5d}   reverse {row['reverse']:9.3f}   forward {row['forward']:8.3f}   "
                  f"fwd train/test {fwd_train:8.3f} / {fwd_test:8.3f}   ESS {row['ess']:.3f}   "
                  f"({time.time() - t0:.0f} s)", flush=True)
        if step == N_STEPS:
            break
        opt.zero_grad()
        (reverse + forward).backward()
        opt.step()
    return history


if __name__ == "__main__":
    if CONFIGS_FILE.exists():
        print(f"configs already done ({CONFIGS_FILE.name})", flush=True)
    else:
        t0 = time.time()
        configs = cluster_configs(np.random.default_rng(40))
        np.savez(CONFIGS_FILE, phi=configs, L=L, m2=M2_C, lam=LAM, every=EVERY)
        print(f"{N_CONFIGS} cluster configs (every {EVERY} updates) in {time.time() - t0:.0f} s", flush=True)
    configs = torch.from_numpy(np.load(CONFIGS_FILE)["phi"]).to(torch.get_default_dtype())
    data_train, data_test = configs[:N_TRAIN], configs[N_TRAIN:]

    if FLOW_FILE.exists():
        print(f"flow already trained ({FLOW_FILE.name})", flush=True)
        flow = transfer(torch.load(FLOW_FILE)["state_dict"], L)
    else:
        flow = transfer(torch.load(stage_file(L, M2_C))["state_dict"], L)
        torch.manual_seed(41)
        t0 = time.time()
        history = train_fkl(flow, data_train, data_test)
        torch.save({"L": L, "m2": M2_C, "lam": LAM, "state_dict": flow.state_dict(), "history": history,
                    "seconds": time.time() - t0}, FLOW_FILE)
        print(f"saved {FLOW_FILE.name} ({time.time() - t0:.0f} s)", flush=True)

    # Same seeds for any n: the first 500k proposals (and chain steps) of a longer run are those of the 500k run.
    n = int(sys.argv[1]) if len(sys.argv) > 1 else N_SAMPLES
    out = fkl_samples_file(n)
    if out.exists():
        print(f"samples already done ({out.name})")
    else:
        torch.manual_seed(42)
        t0 = time.time()
        M, logw = flow_m_logw(Z2Symmetrized(flow), n, M2_C, LAM)
        idx, accepted = independence_metropolis(logw, np.random.default_rng(42))
        print(f"{n} proposals + chain in {time.time() - t0:.0f} s, acceptance {accepted[1:].mean():.3f}")
        np.savez(out, M=M, logw=logw, idx=idx, accepted=accepted, L=L, m2=M2_C, lam=LAM)
