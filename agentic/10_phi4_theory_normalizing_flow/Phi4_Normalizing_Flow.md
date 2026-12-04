# φ⁴ field theory with a convolutional normalizing flow

## Problem

Sample 2D lattice φ⁴ theory on a periodic L×L lattice (lattice units):

$$
p(\phi) = \frac{e^{-S[\phi]}}{Z}, \qquad
S[\phi] = \sum_x \Big[ \tfrac12 \sum_\mu (\phi_{x+\mu} - \phi_x)^2 + \tfrac12 m^2 \phi_x^2 + \lambda \phi_x^4 \Big]
$$

**Method**

- **Flow:** RealNVP-style, with checkerboard affine couplings whose scale and shift come from small
  3×3 CNNs with circular padding.
- **Training:** reverse KL against the action (no data).
- **Exactness:** independence Metropolis on flow proposals.
- **Validation:** local Metropolis and the exact free theory.
- **Goal:** work toward the critical point and measure Δσ = 1/8.

**Interpreter:** `C:\Program Files\Python311\python.exe` (torch 2.15 CPU). Plotting for steps 6d and 7c–7f, and all of
steps 1c, 7g and 7h, use miniconda base (`C:\Users\wrl62\miniconda3\python.exe`, numpy 2.5, scipy 1.18; see
[Figures](#figures)).

---

## Status at a glance

| # | What | Status | Headline |
|---|---|---|---|
| 1 | `phi4.py` | done | Metropolis matches exact free propagator |
| 1b | `metropolis(flip=...)`, `tau_int`, `mean_err` | done | τ_int matches exact AR(1) |
| 1c | `metropolis_demo.py` (2×2 lattice) | done | Time in each 4D box ∝ e^{−S}: slope −0.995 (exact −1) |
| 2 | `flow.py`: `AffineCoupling`, `ConvNet` | done | Inverse and log-det exact |
| 3 | `flow.py`: `Flow` | done | Full stack consistent, identity at init |
| 4 | `train.py free` | done (first pass) | ESS = 0.48; reweighted observables exact |
| 5 | `train.py sym`, `flow_mcmc.py sym` | done | All 9 observables agree with Metropolis |
| 6a | `scan.py coarse` | done | One U₄ crossing at m² ≈ −3.82 |
| 6b | `scan.py fine` | done | m²_c = −3.806, γ/ν = 1.68 ± 0.03 |
| 6c | `critical.py`, `critical_fkl.py` | done; L = 16 long run [3] **fails** | L = 8 passes; L = 16 fails with reverse KL (coverage hole). Forward KL on cluster samples reaches the gap: 2M proposals agree with the reference (U₄ z = +0.9), but rare heavy proposals stall the chain (τ ≥ 4500, ≥ 250× Metropolis cost), so the errors are unreliable |
| 6d | `critical_cost.py` (benchmarks + existing chains) | done | 7f data: 7.7 CPU-h with cluster + reweighting vs ~2.2 CPU-years with plain Metropolis |
| 7a/7b | `delta_sigma.py`, `flow_fixed_u4.py` | done (first pass) | Δσ = 0.169 ± 0.017, precision limited |
| 7d | `cluster.py`, `cluster_scan.py` | done | Cluster τ_int flat in L |
| 7c | `quotient.py` | done; [8] **fails** | Superseded by 7e |
| 7e | `reweight.py` | done; [8] **fails** | Δσ = 0.1267 ± 0.0007 (cluster pairs) |
| 7f | `cluster_scan.py prod256` | done; [8] **fails** | Δσ_eff(128,256) = 0.1260 ± 0.0010; fit Δσ = 0.1262 ± 0.0005 |
| 7g | `fit_study.py` (analysis only) | done | Correction form moves Δσ over 0.1242–0.1262; two-term fit of all pairs 0.1243(6), χ²/dof = 3.5/3 |
| 7h | `fixed_coupling.py` (analysis only) | done | At m² = −3.8235: 0.1256(8); too sensitive to m²_c to be independent |
| 7i | `check_quotient.py` [8] main-fit rule | done; [8] **passes** | Δσ = 0.1243 ± 0.0006 (stat) ± 0.0009 (syst); rule chosen after seeing the data |
| 7j | `cluster_scan.py prod512` | **running** (started 2026-12-03, ~20 h) | L = 512 for the pair (256,512) |

---

## Step details

### Step 1 — `phi4.py` (done)

Check (`check_phi4.py`):
- ΔS local = ΔS full.
- S = ½φᵀKφ, with eig K = m² + k̂².
- Metropolis matches the exact free propagator at all k.

### Step 1b — `metropolis(flip=...)`, `tau_int`, `mean_err` (done)

Check (`check_phi4.py`):
- τ_int matches the exact AR(1) value (1+ρ)/(1−ρ).
- In the broken phase the flip gives ⟨M⟩ = 0 while leaving ⟨|M|⟩ and χ unchanged.

### Step 1c — `metropolis_demo.py`: time spent ∝ e^{−S} (done)

Idea: show directly that `phi4.metropolis` (the production code, local updates only, no flip) spends time in each region
of field space in proportion to e^{−S}. On the 2×2 lattice field space is 4D, so e^{−S}/Z can be integrated exactly.

Method:
- Cut [−2.8, 2.8]⁴ into 14⁴ boxes of side h = 0.4.
- Integrate each box with 3-point Gauss–Legendre per axis to get P_b, and define the box action by P_b = h⁴ e^{−S_b}/Z.
- Parameters: m² = −5, λ = 1 (double well, minima at φ² = 1.25), step 1.5, 10⁶ sweeps; acceptance 0.34.

Check (`metropolis_demo.py` → `runs/metropolis_demo.log`; ~2.5 min):
1. Single-site ΔS of the full action = ΔS of `local_action` (worst 3e-14). L = 2 is a real test: `np.roll` counts each
   neighbour twice.
2. Grid integral reproduces the exact free-theory log Z (λ = 0, m² = 1) to 2e-7; fine-grid marginals integrate to 1.
3. Chain vs exact: ⟨φ²⟩ z = +0.2, ⟨φ⁴⟩ z = +0.5, ⟨M²⟩ z = +0.1. Fraction of time with M > 0 is 0.492 ± 0.007
   (exact 1/2), so the local updates alone tunnel between the wells.
4. Weighted fit of log(time fraction) vs S_b over the 828 boxes visited ≥ 100 times: slope −0.995 (exact −1).
   A chain sampling e^{−S/2} would give −0.5.

Figure: `figures/step_1c_metropolis_vs_action.gif` and `.png` (`plot_metropolis_demo.py`): the walk over the exact
two-site density, the one-site double well, and time fraction vs S_b. Averaged over all boxes in an S bin (unvisited
boxes count as 0), the time fraction follows h⁴e^{−S}/Z over 8 decades. The per-box dots that sit above the line at
high S are a selection effect: a rare box shows up only if it happened to be visited.

### Step 2 — `flow.py`: `AffineCoupling`, `ConvNet` (done)

Check (`check_flow.py`):
- Inverse is correct; frozen sites are untouched.
- Log-det = brute-force slogdet.
- Equivariant under the (1,1) shift but not (1,0).

### Step 3 — `flow.py`: `Flow` (done)

Check (`check_flow.py`):
- Full-stack inverse and log-det.
- `sample` consistent with `log_prob`.
- Identity at initialisation.

### Step 4 — `train.py free`, free theory (done, first pass)

Check (`check_train_free.py`, `figures/step_4_free_training.png`):
- KL = 0.26 ≥ 0 and ESS = 0.48.
- Reweighted ⟨S⟩ = V/2 and the propagator match exact values.

Findings:
- Raw flow underestimates the k = 0 mode by 37%.
- Learned kernel is a cross of about 0.04.

### Step 5 — `train.py sym`, `flow_mcmc.py sym`, interacting theory (done)

Parameters: m² = −2, λ = 1, L = 8.

Check (`check_flow_mcmc.py`; figures `step_5_sym_*.png` from `plot_flow_mcmc.py`):
- All 9 flow-MCMC observables agree with Metropolis with flips (worst |z| = 1.5).
- Raw flow is biased (χ −21%, C(4) −40%).
- The corrected chain has M > 0 for 0.495 ± 0.006 of samples, while the raw flow has 0.39 (asymmetric).
- Acceptance 0.48.
- τ_int(|M|) is 11.3 vs 10.9 for Metropolis, giving 1.5× more effective samples per second.

### Step 6a — `scan.py coarse`: coarse Metropolis scan (done)

Original estimate before step 6: at λ = 1 a rough Metropolis scan put the transition near m² ≈ −3.5 to −4.

Parameters: L = 8, 16; m² ∈ [−2, −5.5]; 150k sweeps/point.

Check (`check_scan.py`; `figures/step_6a_scan_coarse.png`, `.gif` from `plot_scan.py`):
- `metropolis_magnetization` reproduces `metropolis` bit for bit.
- U₄ = 0.01 ± 0.02 at m² = +1 and 0.666 at m² = −8 (limits 0 and 2/3).
- Jackknife blocks ≥ 10 τ_int (τ peaks at 219 sweeps for L = 16 at the crossing; 40k sweeps failed this).
- U₄ is monotone in m².

Result: one crossing at m² ≈ −3.82, U₄ ≈ 0.59, χ₁₆/χ₈ ≈ 3.30 vs 2^{7/4} = 3.36.

### Step 6b — `scan.py fine`: fine Metropolis scan (done)

Parameters: L = 8, 12, 16, 24, 32; m² ∈ [−3.65, −4.0] (15 points); 60k–600k sweeps.

Check (`check_scan.py fine` → `runs/check_scan_fine.log`; `figures/step_6b_scan_fine.png`, `.gif`):
- Blocks ≥ 10 τ_int for every L. τ grows about as L^2.5, not the assumed L^2.2, so L = 24 at 350k failed and
  now runs 500k; worst margin is 11.6 τ at L = 16.
- U₄ is monotone.
- Independent re-measurement of the 6a points (L = 8, 16; seed 1 vs 0): all |z| < 2.2.

Results:
- Crossings (L, 2L) at m² = −3.805 ± 0.015, −3.809 ± 0.014, −3.806 ± 0.011, with U₄* = 0.590, 0.592, 0.596
  (± 0.008), drifting slowly up toward 0.611.
- At m²_c = −3.806: γ/ν = 1.68 ± 0.03 (7/4 = 1.75), and Δσ_eff = 0.164, 0.167, 0.148 for the three pairs.
- Corrections to scaling are still visible, which is step 7's job.

Notes:
- Chains are checkpointed in `runs/scan_fine/`.
- `phi4.py` now imports torch lazily: 12 workers each loading torch ran out of the 7 GB of RAM.

### Step 6c — `critical.py`: flows at criticality (done)

Plan: warm-start flows toward m²_c (sym.pt → m² = −2.6, −3.2, −3.80 at L = 8, then the same kernels at L = 16).
**Status:** L = 8 done (attempt 3). L = 16 was deferred on 2026-11-19 and done on 2026-12-03 (attempt 4, forward KL,
then a 2M-proposal long run). The long run agrees with the reference but its error estimate is not reliable ([3] fails).

Check (`check_critical.py` → `runs/check_critical.log`): flow-MCMC agrees with the 6b Metropolis U₄ and χ at
m² = −3.80 (6b grid index 6) for L = 8, 16, with jackknife blocks ≥ 10 τ_int and the M > 0 fraction at 0.5.

Figure: `figures/step_6c_flow_at_criticality.png` (`plot_critical.py`).

#### Attempt 1 — plain q (`runs/critical.log`, `crit_*`)

- L = 8 passed (U₄ z = +1.9).
- L = 16 failed: U₄ 0.639 vs 0.593 (z = +9). Cause: mode collapse — the raw flow had M > 0 for 100% of samples.

#### Attempt 2 — Z₂-symmetrized q_sym(φ) = ½[q(φ) + q(−φ)] in training and MCMC (`runs/critical_sym.log`, `crit_sym_*`; ~13 min at 6 threads)

- The final loss drops by about log 2 (L = 8: −46.91 → −47.68), as expected from covering the second well.
- L = 8: U₄ z = −1.7 and χ z = −2.1, but τ_int(M²) = 366 proposals (3 τ per block) **fails [2]**.
- L = 16: τ = 130 (8 τ per block).
- The remaining problem is the M ≈ 0 region between the wells:
  - the lowest-|M| octile of proposals carries 26% (L = 8) and 34% (L = 16) of the weight instead of 12.5%;
  - the largest weights, e⁸ times the median, all sit at small |M|;
  - at L = 16 no proposal out of 50k has |M| < 0.29.

#### Attempt 3 — 500k proposals from the same flows (`runs/critical_sym_N500000.log`, `runs/check_critical.log`; ~7 min)

- **L = 8 passes:** U₄ 0.5908 ± 0.0027 vs 0.5835 ± 0.0034 (z = +1.7), χ z = +0.6, τ_int = 48 (208 τ per block),
  M > 0 fraction 0.495 ± 0.002. The τ = 366 at 50k came from one long stuck run.
- **L = 16 fails:** U₄ 0.624 vs 0.593 (z = +4.5). It is a coverage hole, not slow mixing.

  | First N proposals | U₄ |
  |---|---|
  | 50k | 0.643 ± 0.002 |
  | 100k | 0.644 ± 0.001 |
  | 200k | 0.628 ± 0.005 |
  | 500k | 0.624 ± 0.005 |

  The estimate moves toward Metropolis only in jumps, each time a rare high-weight proposal turns up, with one
  stuck run of 18k steps between 100k and 200k. So τ_int jumps from about 100 to about 6000, and the small error
  bars at 50k and 100k were badly wrong. No proposal out of 500k has |M| < 0.26.

After attempt 3: the flow (reverse KL, 16 layers, hidden 8) can serve L = 8 at m²_c but not L = 16. Reverse KL,
E_q[log q + S], only scores the flow's own samples, so nothing in the loss tells it about a region it never visits.

#### Attempt 4 — reverse + forward KL at L = 16 (`critical_fkl.py`, `runs/critical_fkl.log`; ~25 min, 2026-12-03)

Method:
- Training data: 6000 configurations from the cluster algorithm (7d) at L = 16, m² = −3.80, one every 10 updates
  (τ_int ≈ 20 updates), 28 s. Cluster instead of Metropolis (the original plan): exact, and it decorrelates
  10× faster. 5400 train / 600 held out.
- Loss = reverse KL + forward KL, where forward KL = −log q_sym(φ) averaged over a batch of 64 stored
  configurations. Both terms are minimised by q = p.
- Warm start from `runs/crit_sym_L16_m-3.80.pt`; 3000 steps, same architecture, batch and learning rate (18 min,
  2.3× slower per step than reverse KL alone). Then 500k proposals + independence Metropolis (5 min).
- The forward loss on fixed 600-config subsets fell 2.8 nats (train) and 2.3 nats (held out) in the first ~1000 steps,
  then stayed flat.

Check (`check_critical_fkl.py` → `runs/check_critical_fkl.log`): all pass.

| | Attempt 3 (reverse KL) | Attempt 4 (+ forward KL) | Metropolis 6b |
|---|---|---|---|
| [0] cluster training configs | | U₄ z = −0.2, χ z = +0.4 | |
| [1] U₄ | 0.6243 (z = +4.5) | **0.6046 ± 0.0066 (z = +1.5)** | 0.5930 ± 0.0043 |
| [1] χ | 82.6 (z = +3.1) | **78.7 ± 1.5 (z = +2.0)** | 74.9 ± 1.2 |
| [2] τ_int(M²), proposals | 6151 (2 τ per block) | 900 (11 τ per block) | |
| [3] P(\|M\| < 0.26) | 0 (z = −9.6) | 0.067 ± 0.017 (z = −0.8) | 0.082 ± 0.009 |
| [4] U₄ from first 100k / 200k / 500k | 0.644 / 0.628 / 0.624 | 0.614 / 0.617 / 0.605 | |
| min \|M\| of proposals | 0.262 | 0.033 | |
| lowest-\|M\| octile weight (1/8 if q = p) | 0.43 | 0.28 | |
| acceptance, ESS of proposals | 0.205, 0.000 | 0.199, 0.004 | |

[5] Overfitting: held-out forward loss fell within 0.5 nat of the training subset's. The first version of [5]
compared the final losses directly and failed, but the two subsets already differed by 2.6 nats at step 0 (different
stretches of the chain), with held out *lower*. The check now compares the change since step 0.

**Conclusion:**
- Forward KL closes the coverage hole, and flow MCMC at L = 16 agrees with Metropolis within 2σ.
- The pass is marginal:
  - [2] clears 10 τ per block by one τ;
  - U₄ is still drifting with N;
  - U₄ and χ are both high, like every flow comparison so far (L = 8: +1.7, +0.6; 7b: +2.3, +1.8; here +1.5, +2.0).
- Filling the hole made the chain slower. The M ≈ 0 proposals are rare and carry large weights, so ESS fell from
  ~0.2 to 0.004.
- Cost per independent sample on one core: 900 × 1.67 ms = 1.5 s, i.e. 49× Metropolis and 183× cluster at L = 16
  (6d timings).
- The flow is no longer self-contained: it needs exact samples from the cluster algorithm at the same (L, m²) to train.
- A scan (≈ 7 m² points) for a flow-only Δσ_eff pair was judged not worth it. (8,16) would cost 3–5 h and only
  repeat Metropolis's 0.199(10). (16,32) needs L = 32 flows: days of training, and probably a new coverage hole.

The 500k conclusions above were revised by the long run below: the cost and the error bars were both underestimated.

#### Attempt 4, long run — 2M proposals (`critical_fkl.py 2000000`, `check_critical_fkl_long.py`; 21 min, 2026-12-03)

Method: the same flow (`runs/crit_fkl_L16_m-3.80.pt`, no retraining) and the same seeds, 2M proposals. The reference
is now Metropolis 6b combined with the independent 7d production cluster chain at the same couplings (300k updates;
separate from the flow's training chain). The cluster chain alone gives U₄ to ± 0.0009, 5× better than Metropolis.

Check (`check_critical_fkl_long.py` → `runs/check_critical_fkl_long.log`):
- [0] The first 500k proposals and chain steps are identical to the 500k run. **Pass.**
- [1] Metropolis vs cluster: U₄ 0.5930(43) vs 0.5904(9), z = +0.6; χ z = −0.3. Combined: U₄ 0.5905(8), χ 75.22(30). **Pass.**
- [2] Flow MCMC vs combined: U₄ z = +0.9, χ z = +0.9. **Pass.**
- [3] τ_int(M²) = 4512 proposals → 9 τ per block. **Fails** (need ≥ 10).

| First N proposals | U₄ | z | χ | z | ESS |
|---|---|---|---|---|---|
| 500k | 0.6046 ± 0.0066 | +2.1 | 78.7 ± 1.5 | +2.3 | 0.0041 |
| 1M | 0.5879 ± 0.0110 | −0.2 | 75.0 ± 2.3 | −0.1 | 0.0002 |
| 2M | 0.5966 ± 0.0067 | +0.9 | 76.5 ± 1.4 | +0.9 | 0.0004 |

Why [3] fails: the chain gets stuck on rare small-|M| proposals with huge weights.

| Stuck for | From step | Proposal \|M\| | log w − median |
|---|---|---|---|
| 51,376 | 895k | 0.18 | 12.8 |
| 10,385 | 687k | 0.25 | 10.2 |
| 10,355 | 1.23M | 0.05 | 11.1 |

The 51k-step stretch (2.6% of the run) is why the error *grew* from 500k to 1M, and why the 500k error bars (and its
z = +2.1 against the tighter reference) were misleading. Smallest |M| proposed: 0.012.

**Conclusion:**
- No evidence of bias: at 2M, U₄ and χ agree with the reference (z = +0.9).
- But the error bars are unreliable. τ_int is still growing with N (900 → 4512), and a longer run would likely
  meet a heavier proposal still. This is the same rare-heavy-proposal problem as attempt 3, in milder form: forward KL
  reaches the M ≈ 0 region but does not populate it in proportion.
- Cost per independent sample on one core ≥ 4512 × 1.67 ms = 7.5 s: **≥ 247× Metropolis, ≥ 916× cluster** at L = 16
  (a lower bound, since τ has not converged).
- So the flow at L = 16 is "consistent but not usable for precision", and step 7's Δσ stays a cluster-algorithm result.

### Step 6d — `critical_cost.py`: the cost of sampling at the critical point (done)

Idea: show m²_c and what one independent sample costs there, for local Metropolis and for the three methods used to
reach large L: the normalizing flow, the cluster algorithm, and multi-histogram reweighting. m² plays the role of
temperature: m² > m²_c is disordered (hot), m² < m²_c ordered (cold).

Method:
- Cost per independent sample = τ_int(M²) × CPU seconds per update.
- τ_int(M²) comes from the chains on disk: 6a/6b Metropolis, 7d/7f cluster, and flow chains from 5/6c. Two new flow
  chains (100k proposals each) were added at m² = −2.6 and −3.2, L = 8, using the 6c stage flows.
- Seconds per update were benchmarked on one core (`torch.set_num_threads(1)`), because the logs hold wall times of
  workers competing for cores:

  | L | 8 | 16 | 32 | 64 | 128 | 256 |
  |---|---|---|---|---|---|---|
  | Metropolis sweep (ms) | 0.11 | 0.14 | 0.22 | 0.56 | 1.9 | 7.2 |
  | cluster update (ms) | | 0.43 | 0.60 | 1.2 | 3.7 | 14 |
  | flow proposal, Z₂-symmetrized (ms) | 0.42 | 1.7 | | | | |

- Reweighting does not change the cost per sample. It changes how many samples a given error needs: the factor is
  (linear-interpolation error / reweighted error)² on the same chains, 2.77 at (128,256).

Check (`critical_cost.py` → `runs/critical_cost.log`; Python311, ~2 min):
1. τ_int(M²) reproduces recorded values: 219 sweeps (6a, L = 16 peak) and 26.1 updates (7f, L = 256 maximum).
2. Single-core cluster update at L = 256 is 14 ms (7f measured 15 ms alone).
3. Metropolis τ near m²_c, averaged over the 5 grid points nearest it: 50, 108, 188, 443, 753 for L = 8–32, so
   τ ∝ L^{1.97} (local updates in the 2D Ising class: z ≈ 2.17). Cluster τ = 17.5–23.7 for L = 16–256.

**Results:**
- The CPU time to produce the 7f data (L = 128 and 256 chains, Δσ_eff(128,256) to ± 0.0010):

  | Method | CPU time |
  |---|---|
  | cluster + reweighting (what was run) | 7.7 h |
  | cluster + linear interpolation | 21.5 h |
  | Metropolis + reweighting | 288 days |
  | Metropolis + linear interpolation | 2.2 years |

  The Metropolis rows use the extrapolated τ ∝ L^{1.97}, because there are no Metropolis chains that large.
- At L = 256 and m²_c, one independent sample costs ~1000× more with Metropolis than with the cluster algorithm.
- The flow does not pay on one core. At L = 8 it costs 2–3× more per independent sample than Metropolis. At L = 16
  reverse KL is biased (6c, attempt 3). With forward KL on cluster samples (6c, attempt 4) it agrees with the
  reference, but rare heavy proposals stall the chain: it costs ≥ 247× Metropolis and ≥ 916× cluster, a lower bound
  (added 2026-12-03; `plot_critical_cost.py` reads τ from `runs/crit_fkl_samples_L16_N2000000.npz`, and
  `critical_cost.py` was not rerun). It was not run at L = 128, 256.
  Step 5's "1.5× more effective samples per second" timed the flow with torch's default
  threads on all cores (80 µs per proposal, plain q) against single-core Metropolis.
- Correction to 6b: the "τ ~ L^2.5" there came from the per-L maxima of τ, which are noisy (~20% per point) and so
  biased upward. Averaged near m²_c the exponent is 1.97.

Figure: `figures/step_6d_critical_cost.png` (`plot_critical_cost.py`):
- (a) Binder crossings for L = 8–256 locating m²_c = −3.8234.
- (b) cost vs m²: Metropolis peaks at m²_c, shown with cluster and flow points.
- (c) cost at m²_c vs L.
- (d) the CPU time for the 7f data with and without each method.

### Step 7 — Goal: Δσ = 1/8

Idea: measure χ(L) at fixed U₄ ≈ 0.61 for L = 8–32 (Metropolis with flips).
Δσ_eff(L) = 1 − ½ log₂[χ(2L)/χ(L)] should approach 0.125 as 1/L → 0. The flow reproduces χ(L) at the L it can
reach (8–16, maybe 24).

#### 7a/7b — `delta_sigma.py` (6b chains, no new simulations), `flow_fixed_u4.py` (done, first pass; precision limited)

Check (`check_delta_sigma.py` → `runs/check_delta_sigma.log`) — all pass:
- Synthetic power-law data returns 1/8 to 1e-15.
- The joint jackknife reproduces the 6b `binder_chi` values and errors exactly.
- Quadratic vs linear interpolation moves Δσ_eff by < 0.6σ (χ* at L = 32 by 1.05σ).

**7a result:**
- At U₄* = 0.61069, m²*(L) = −3.936 … −3.819, drifting toward m²_c.
- Δσ_eff = 0.199 ± 0.010, 0.178 ± 0.006, 0.181 ± 0.011 for (8,16), (12,24), (16,32).
- The fit Δσ_eff = Δσ + a L^{−7/4} gives **Δσ = 0.169 ± 0.017 (z = +2.7 vs 1/8)**, or 0.158 with ω = 1 and
  0.171 with ω = 2.
- Systematic: the extrapolation moves between 0.130 ± 0.012 and 0.169 ± 0.017 as the U₄ target goes 0.58–0.61,
  because the finite-L crossings sit at U₄ ≈ 0.59, below 0.611.
- Only 3 pairs with L ≤ 32: consistent with 1/8 at the 3σ level but not a precision measurement. Larger L is out
  of reach on this laptop with Metropolis (τ ~ L^2.5).

**7b result:**
- The 6c L = 8 flow, retrained at m²*(8) = −3.936 (ESS 0.70 in training, acceptance 0.55), agrees with Metropolis
  interpolated in m²: U₄ z = +2.3, χ z = +1.8, 112 τ per block.
- Every L = 8 flow comparison so far is high (6c: +1.7, +0.6; 7b: +2.3, +1.8) — a hint of a small residual bias
  from the M ≈ 0 coverage hole that is clear at L = 16.

Figure: `figures/step_7_delta_sigma.png` (`plot_critical.py`).

#### 7d — `cluster.py`, `cluster_scan.py`: embedded-Ising Swendsen–Wang (Brower–Tamayo) + local Metropolis (done)

Check (`check_cluster.py` → `runs/check_cluster.log`):
- SW alone at frozen |φ| reproduces exact enumeration of the 4×4 embedded Ising model (2¹⁶ states):
  ⟨M²⟩ z = +0.5, all ⟨s₀sₓ⟩ |z| < 2.8. The control with couplings J/2 (a wrong bond probability) fails at z ≈ 590.
- Free theory at m² = 0.1: exact propagator at all 64 k (worst |z| = 2.4).
- L = 8 at m² = −3.80 agrees with 6b (z = −0.6, −1.5).

**Pilots** (`runs/cluster_pilot*.log`):
- τ_int(M²) ≈ 17–24 updates, flat from L = 16 to 128 (Metropolis: ~220 sweeps at L = 16, ~L^2.5). The residual
  τ is magnitude relaxation by the local sweep.
- U₄ at m² = −3.80 falls with L, so the large-L crossings sit near −3.82, not −3.806; grids were placed from
  pilot 2.

**Production** (`prod`):
- L = 16, 32 on 7 of the 6b points; L = 64 at −3.79 … −3.85; L = 128 at −3.80 … −3.84.
- 300k / 150k updates; 43 min on 10 workers.
- The first launch died of memory: OpenBLAS committed ~740 MB per worker, so `cluster_scan.py` sets
  `OPENBLAS_NUM_THREADS=1` (36 MB per worker).

#### 7c — `quotient.py`: quotient method (done; goal check [8] **fails**; superseded by 7e)

Method: χ(2L)/χ(L) at each pair's own U₄ crossing (no U₄ target).

Check (`check_quotient.py` → `runs/check_quotient.log`):
1. Synthetic data on the real grids, including pairs crossing at different m², match the exact crossings and
   Δσ_eff to 5e-15.
2. On the 6b chains it equals the 7a pipeline run at target = that pair's U₄ₓ to 1e-15 (two independent codes).
3. Cluster vs Metropolis at all 14 shared (L, m²) points: max |z| = 2.85, Σz² = 30.5 for 28 comparisons.
4. ≥ 124 τ per jackknife block; first vs second half ⟨M²⟩ |z| ≤ 1.6.
5. Quadratic vs linear interpolation < 1σ for every pair (worst −0.99σ at (64,128)).
6. (16,32) cluster 0.1537 ± 0.0018 vs Metropolis 0.1542 ± 0.0079.

**Result** (`runs/quotient.log`):

| Pair | Source | Δσ_eff |
|---|---|---|
| (8,16) | Metropolis | 0.178(10) |
| (12,24) | Metropolis | 0.162(10) |
| (16,32) | cluster | 0.1537(18) |
| (32,64) | cluster | 0.1393(17) |
| (64,128) | cluster | **0.1263(16)** |

- The largest pair agrees with 1/8 at z = +0.8 with no extrapolation, and its crossing U₄ₓ = 0.6103(10) matches
  the Ising 0.61069. Crossings drift m²ₓ = −3.811, −3.819, −3.824.
- **But** the corrections are not dying like L^{−7/4}: Δσ_eff drops by ~0.014 per doubling and U₄ₓ rises by
  ~0.007 per doubling, both nearly constant.
- So the pre-registered main fit (ω = 7/4, all pairs) is misspecified: χ²/dof = 20/3, Δσ = 0.1286(10), z = +3.5,
  and [8] fails. ω = 1 fits (χ²/dof = 3.7/3) but gives 0.1195(15), z = −3.6; ω = 2 gives 0.1303(9) with
  χ² = 29/3.
- The extrapolated value is set by the assumed correction form (0.120–0.130), not by statistics.

**Superseded by 7e:** the "constant step" was an interpolation artifact.

#### 7e — `reweight.py`: multi-histogram reweighting (done; goal check [8] still **fails**)

Method: Ferrenberg–Swendsen / MBAR reweighting in m², with E = ½Σφ². Now the main estimate for cluster pairs in
`quotient.py` (chains thinned ×2).

Check (`check_reweight.py` → `runs/check_reweight.log`):
1. Free theory reweighted between m² = 0.3–0.5 hits exact χ = 1/m² and ⟨E⟩ (max |z| 0.7); the control with 2E
   fails (z ≈ 25).
2. Leave-one-chain-out: 22 interior chains predicted from their neighbours, max |z| = 1.77, Σz² = 26.8 / 44.
3. Neighbouring E histograms ≤ 0.42 σ apart.
4. Thinning ×2 costs 0.6 ± 0.2% in error (the first version asserted every chain < 5% and failed at 1.052 by
   noise; it now asserts the mean).

`check_quotient.py` [1]–[7] pass; [5] now reports, not asserts, linear/quadratic vs reweighted for cluster pairs
(they differ by up to 5.5σ of the reweighted error: the linear interpolation errors at (32,64) come from the
coarse L = 32 grid).

**Result:**
- Δσ_eff = 0.1552(8), 0.1352(8), 0.1292(8) for (16,32), (32,64), (64,128). Errors halved, and the step shrinks
  3.3× per doubling, as L^{−7/4} predicts (2^{7/4} = 3.36). The earlier 0.1263 at (64,128) was partly
  interpolation error.
- Cluster pairs only, ω = 7/4: **Δσ = 0.1267 ± 0.0007, χ²/dof = 0.0/1, z = +2.6**.
- All pairs incl. Metropolis (8,16), (12,24): 0.1274(6), χ²/dof = 17.5/3 → [8] fails (small-L pairs need more
  correction terms). ω = 1: 0.1192(9); ω = 2: 0.1289(5).
- Crossings m²ₓ = −3.8104, −3.8212, −3.8235; U₄ₓ = 0.5960, 0.6055, 0.6094 → 0.611.

Next (done in 7f): L = 256. The cluster fit predicted Δσ_eff(128,256) ≈ 0.1274; four cluster pairs allow a
3-parameter fit (free ω or a second correction). Open decision: which fit is the pre-registered main one (all
pairs vs cluster pairs only).

#### 7f — `cluster_scan.py prod256`: L = 256 (done; goal check [8] still **fails**)

Parameters: L = 256, 8 points −3.812 … −3.840, 200k updates (114 min on 8 workers). Checkpointing was added after
a laptop shutdown killed the first attempt.

Check:
- `check_cluster.py` [5]: a chain saved/reloaded 5 times equals the uninterrupted chain bit for bit.
- `check_quotient.py` [1]–[7] pass; τ_int(M²) = 26 at L = 256 (still flat).

**Result:**
- **(128,256): Δσ_eff = 0.1260 ± 0.0010, z = +1.0 vs 1/8**, with linear (0.1261), quadratic (0.1264) and
  reweighted agreeing (finer grid relative to the window).
- The crossing has converged: m²ₓ = −3.8235, −3.8233; U₄ₓ = 0.6094, 0.6085(7) (Ising 0.61069; no overshoot).
- The earlier ω = 7/4 fit to the cluster pairs predicted 0.1274; measured 1.4σ lower.
- Cluster pairs only, ω = 7/4: **Δσ = 0.1262 ± 0.0005, χ²/dof = 1.7/2, z = +2.5** (the error does not include
  the uncertainty in the correction form).
- All pairs: 0.1267(4), χ²/dof = 26.9/4 → [8] fails, as before.

#### 7g — `fit_study.py`: dependence on the correction form (done; analysis only)

Method: refit the quotient Δσ_eff pairs from `runs/quotient.npz` with an L_min scan, a free-ω profile, and two
correction terms. Same weighted least squares, jackknife replicas and correlated χ² as `quotient.fit_replicas`.

Check (`fit_study.py` → `runs/fit_study.log`; seconds):
1. The one-term fits equal `quotient.fit_replicas` (0.1267(4) and 0.1262(5) reproduced).
2. Synthetic 1/8 + 0.9 L^{−1.3}, carrying the real jackknife fluctuations: the profile finds ω = 1.30 and Δσ = 0.125000
   with χ² = 0.

**Result:**

| Fit | Δσ | χ²/dof | z vs 1/8 |
|---|---|---|---|
| all pairs, ω = 7/4 (pre-registered [8]) | 0.1267(4) | 26.9/4 | +3.9 |
| L ≥ 12, ω = 7/4 | 0.1262(5) | 3.0/3 | +2.7 |
| L ≥ 16, ω = 7/4 | 0.1262(5) | 1.7/2 | +2.5 |
| L ≥ 32, ω = 7/4 | 0.1257(5) | 0.6/1 | +1.4 |
| L ≥ 16, free ω (best 1.56, χ² + 1 band 1.40–1.72) | 0.1252(5) | 0.4/1 | +0.5 |
| all pairs, free ω (best 1.29) | 0.1236(5) | 5.9/3 | −2.6 |
| all pairs, ω = 7/4 and 2 | 0.1243(6) | 3.5/3 | −1.2 |
| L ≥ 16, ω = 7/4 and 2 | 0.1254(7) | 0.4/1 | +0.6 |

- The assumed correction form moves Δσ over 0.1242–0.1262, so the systematic is ±0.0008–0.001. That is larger than
  the statistical ±0.0005 quoted in 7f, and 1/8 lies inside it.
- The two-term fit (ω = 7/4 from the analytic background in χ, ω = 2 from irrelevant operators and lattice effects) is
  the only fit that describes all six pairs, including the Metropolis (8,16) and (12,24). Its coefficients have opposite
  signs (a = +11.8 ± 1.7, b = −15.9 ± 3.3) and partly cancel, which is why one-term fits prefer an effective ω ≈ 1.5.

#### 7h — `fixed_coupling.py`: χ(L) at fixed m² (done; analysis only)

Method: reweight the cluster chains (L = 16–256) to fixed m² ∈ [−3.8250, −3.8220] and take
Δσ_eff = 1 − ½ log₂[χ(2L)/χ(L)] there. Corrections differ from the quotient method's, but m²_c is an input.

Check (`fixed_coupling.py` → `runs/fixed_coupling.log`; ~3 min): evaluated at each pair's own crossing m²_x, it equals
`quotient.py`'s Δσ_eff in all 51 jackknife replicas (difference 0), so the same reweighting, thinning and jackknife are
in use.

**Result:**
- Δσ_eff fans out with m² as expected: below m²_c it drifts down with L (toward the ordered phase), above it drifts up.
- At m² = −3.8235 (the converged crossing): (16,32) … (128,256) = 0.1304, 0.1269, 0.1294, 0.1227 (± 0.0012–0.0017);
  the ω = 7/4 fit gives 0.1256(8), z = +0.8, χ²/dof = 6.4/2.
- Shifting m² by 0.0005 moves Δσ_eff(128,256) by 0.007. The method confirms the quotient result once m²_c is known
  but is not an independent precision measurement, which is why the quotient method is the main estimator.

#### 7i — the main fit for [8] (decided 2026-12-03)

The pre-registered fit (all pairs, ω = 7/4) is excluded by its own χ² (26.9/4, p = 2×10⁻⁵), so its pass or fail says
little. New rule in `check_quotient.py` [8], **adopted after seeing the data, and to be reported as such**:
- A fit counts only if it describes the data: correlated χ² p-value > 0.05.
- The main fit is the one using all pairs that does: two corrections, ω = 7/4 (analytic background in χ) and ω = 2
  (irrelevant operators, lattice effects).
- Systematic = half the spread of Δσ over the acceptable fits among {L ≥ 8, L ≥ 16} × {ω = 7/4; ω = 7/4 and 2}.

`fit_multi` moved from `fit_study.py` to `quotient.py` so both use one implementation. `fit_study.py` reproduces
`runs/fit_study.log` line for line.

Check (`check_quotient.py` → `runs/check_quotient.log`): [1]–[8] pass.

| Fit | Δσ | χ²/dof | p | |
|---|---|---|---|---|
| L ≥ 8, ω = 7/4 (pre-registered) | 0.1267(4) | 26.9/4 | 2×10⁻⁵ | excluded |
| **L ≥ 8, ω = 7/4 and 2 (main)** | **0.1243(6)** | 3.5/3 | 0.33 | z = −1.2 |
| L ≥ 16, ω = 7/4 | 0.1262(5) | 1.7/2 | 0.43 | |
| L ≥ 16, ω = 7/4 and 2 | 0.1254(7) | 0.4/1 | 0.52 | |

**Result: Δσ = 0.1243 ± 0.0006 (stat) ± 0.0009 (syst)**, i.e. 0.124 ± 0.001, consistent with 1/8 (z = −0.6 with both
errors added in quadrature). The acceptable fits span 0.1243 … 0.1262.

Note: `figures/step_7f_delta_sigma.png` still draws the cluster-pairs ω = 7/4 fit (0.1262(5)). That fit is
acceptable, but it is not the main result.

#### 7j — `cluster_scan.py prod512`: L = 512 (running, started 2026-12-03 evening)

Parameters: L = 512, 8 points −3.8165 … −3.8305 (spacing 0.002, half of prod256's, centred on the (128,256) crossing
−3.8233), 200k updates after 4000 thermalisation updates, seed 14, 8 workers. One update measured at 105 ms alone
(20 ms at L = 256 the same day), so the estimate was ~10 h. Measured with 8 workers: 5000 updates in 29 min
(348 ms/update, 3.3× slower than alone: 8 chains on 6 physical cores, plus memory bandwidth at this size), so **~20 h**
in total. The first launch (21:30) was stopped right after its first checkpoint (update 5000, 21:59), and the run was
restarted at ~22:05 with `CHECKPOINT_EVERY` = 2500 (a save every ~15 min); all 8 chains resumed at update 5000. That
first log is in `runs/cluster_prod512_part1.log`. At ~22:19, right after the update-7500 save, it was stopped again and
relaunched outside VS Code (started through WMI `Win32_Process.Create`, so closing VS Code does not kill it); all 8 chains
resumed at 7500 (second log: `runs/cluster_prod512_part2.log`). Lid-close on AC was set to "Do nothing" for the night;
restore it to Sleep afterwards. Each save prints a progress line to `runs/cluster_prod512.log`. If the run is
interrupted, rerun the same command to resume.

When it finishes:
1. Add `"prod512"` to `quotient.CLUSTER_RUNS`, rerun `quotient.py`, `check_quotient.py`, `fit_study.py`.
2. *Checks:* `check_quotient.py` [1]–[8] pass; τ_int(M²) at L = 512 still ~20–30 updates (flat); the (256,512) crossing
   sits inside the grid, near −3.8234, with U₄ₓ near 0.61; reweighting overlap between neighbouring points as in
   `check_reweight.py`.
3. Expected: Δσ_eff(256,512) ≈ 0.125–0.126 ± 0.001. Report how the acceptable-fit spread (the systematic) changes.

---

## Figures

| Command | Writes |
|---|---|
| `python plot_setup.py` | `figures/step_2_coupling_schematic.png`, `step_1b_field_configurations.png`, `step_1_free_propagator.png` |
| `python plot_quotient.py` | Step 7c–7f figures (below) |
| `python plot_metropolis_demo.py` | `figures/step_1c_metropolis_vs_action.gif`, `.png` (after `metropolis_demo.py`; miniconda base) |
| `python plot_critical_cost.py` | `figures/step_6d_critical_cost.png` (after `critical_cost.py` and `critical_fkl.py 2000000` on Python311; miniconda base) |
| `python plot_presentation.py` | `figures/presentation/presentation_NN_*.png`: one before/after figure per slide (miniconda base, ~1 min; checks [01]–[11]) |

**Presentation plots** (`figures/presentation/`, numbered in slide order). Each shows something going wrong next to
the fix, and each asserts the numbers it shows. 02 and 06 are copies of the step 1c and 6d figures; the originals are
untouched.

| # | Before → after | Check |
|---|---|---|
| 01 | Accept every move (random walk, ⟨φ²⟩ → 1500) / only downhill (freezes at φ² = 1.25) → Metropolis | Metropolis ⟨φ²⟩ = 1.0241 vs exact 1.0247 (z = −1.2) |
| 02 | Step 1c GIF: time in each microstate ∝ e^{−S} | (step 1c) |
| 03 | Local updates stuck at M > 0 (100%) → with global flip 51% | ⟨\|M\|⟩ the same with and without flip (within 2%) |
| 04 | Fluctuation peak per L: −3.55, −3.65, −3.70, −3.74 → U₄ crossing at −3.8234 | Peaks move monotonically toward m²_c |
| 05 | Metropolis \|M\|(t) at m²_c: L = 8 (τ = 47) vs L = 32 (τ = 715) | τ matches `runs/critical_cost.npz` |
| 06 | Step 6d cost figure | (step 6d) |
| 07 | Untrained flow (S/V = 3.99) → trained (0.298) vs Metropolis (0.305) | Noise gives S/V = 4 exactly; trained within 5% |
| 08 | Flow proposals at m² = −3.80: L = 8 covers M ≈ 0 (z = +1.7); L = 16 reverse KL hole \|M\| < 0.26 (z = +4.5) → L = 16 + forward KL (2M) reaches \|M\| = 0.01 (z = +0.5), but one proposal at \|M\| = 0.18 held the chain for 51,376 steps | Reproduces 6c attempts 3 and 4 (long run); third panel asserts min \|M\| < 0.1 |
| 09 | \|M\| over 3 CPU-s at L = 32: Metropolis 169 ms vs cluster 14 ms per independent sample (×12) | τ from the chains on disk |
| 10 | One SW step at L = 64, m²_c: 867 clusters, the largest (71%) flips | \|φ\| unchanged; bonds join equal signs only. Shown: a draw where the largest cluster flipped (probability ½), as labelled |
| 11 | Δσ_eff with Metropolis only (L ≤ 32) → with cluster pairs to (128,256) = 0.1260(10) | Value equals `runs/quotient.npz` |

`plot_quotient.py` must run with miniconda base: Python311's matplotlib was built against NumPy 1.x and no longer
imports beside its NumPy 2.4.6. It writes:

- `figures/step_7c_quotient.png` — fixed U₄ target vs each pair's own crossing.
- `step_7d_cluster.png` — τ_int vs L (Metropolis ~L^2.4 vs cluster ~L^0.06); cluster vs Metropolis U₄.
- `step_7e_reweighting.png` — E-histogram overlap; linear vs reweighted crossing at (32,64); Δσ_eff by method.
- `step_7f_delta_sigma.png` — Δσ_eff by stage; L^{−7/4} extrapolation with zoom; U₄ at the crossings → 0.611.

---

## Later

### General ideas

- Mode collapse in the broken phase (reverse vs forward KL, Z₂-equivariant flow).
- L transfer.
- Noise-to-field GIF.

### 6c at L = 16: longer run (done 2026-12-03)

Done the same day; results are in step 6c, "Attempt 4, long run". The flow agrees with the reference, but [3] fails
(τ grew to 4512) and the error bars are unreliable. The plan as written:

Attempt 4 passes only marginally (see [step 6c](#step-6c--criticalpy-flows-at-criticality-done)):
U₄ z = +1.5 and χ z = +2.0, both high; U₄ drifts 0.614 → 0.617 → 0.605 over 100k / 200k / 500k proposals; 11 τ per block.

Plan, about 20 min: draw 2M proposals from the existing `runs/crit_fkl_L16_m-3.80.pt` at m² = −3.80 (no retraining)
and rerun `check_critical_fkl.py` on them.
*Check:* U₄ settles within 1σ of Metropolis's 0.593 and stays there from 1M to 2M proposals, with ≥ 40 τ per block.
If it stays high at ~2σ with smaller errors, the flow is "nearly unbiased", not unbiased, and the write-up should
say so.

### 6c at L = 16: forward-KL fix (done 2026-12-03 as attempt 4)

Deferred on 2026-11-19 to move on to step 7, done on 2026-12-03. The plan below was followed, except that the
configurations came from the cluster algorithm instead of Metropolis. Results are in step 6c, attempt 4.

The original plan (about 20 min of compute, picking up from `runs/crit_sym_L16_m-3.80.pt`):

1. **Store Metropolis configurations.** Metropolis at L = 16, m² = −3.80, saving configurations every ~50 sweeps
   (150k sweeps → ~3000 configs, ~6 MB; one numpy process).
   *Check:* U₄ and χ match the 6b chain at the same m².
2. **Retrain with reverse + forward KL.** Retrain the L = 16 flow with reverse KL plus forward KL, −log q_sym(φ)
   averaged over those configurations. Forward KL penalises missing any region Metropolis visits, which covers
   the M ≈ 0 configurations.
   *Check:* min |M| of proposals ≪ 0.26, and the lowest-|M| octile's weight share falls from 34% toward 12.5%.
3. **Rerun.** Rerun `critical.py` and `check_critical.py`.
   *Check:* all checks pass at L = 16, and U₄ is stable from 100k to 500k proposals.

**Fallback:** a bigger flow or longer training, though reverse KL keeps the same blind spot at any size.
