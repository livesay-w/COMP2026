"""Double pendulum, step D1 checks: renderer and equations of motion (no training).

[1] Renderer: the image is bright (> 0.8) at the true elbow and tip, and its brightest pixel is within one pixel of
    one of them; mirror symmetry image(-theta1, -theta2) = left-right flip; 2 pi periodicity in each angle; rotating
    both angles by 90 deg rotates the image by 90 deg (exact on this grid).
[2] Energy: RK4 at the working step DT = 0.005 conserves E from a chaotic start to < 1e-6 (relative) over t = 100,
    and the drift falls by ~2^4 when dt is halved (4th order). (dt = 0.01 gives 1.2e-5: too coarse.)
[3] Small oscillations: started in a normal mode, the motion stays in it (theta2 / theta1 = +-sqrt 2) and oscillates
    at omega^2 = (g / l)(2 -+ sqrt 2), the textbook result for equal masses and lengths (l = 1/2: omega = 1.0824,
    2.6131).
[4] Chaos: two starts 1e-9 apart separate exponentially at high energy (to O(1) by t = 60) and stay close at low
    energy. This is the property any later "draw a chaotic trajectory" demo relies on.
Writes figures/d1_double_pendulum.png.

Run (miniconda base): python check_d1.py > runs/check_d1.log
"""
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from double_pendulum import G, L1, energy, integrate, positions, render2
from pendulum import N, R, X, Y

HERE = Path(__file__).parent
DX = 2 * R / (N - 1)
rng = np.random.default_rng(0)
DT = 0.005  # working RK4 step for every later trajectory


def sample(images, x, y):
    """Bilinear interpolation of images (B, N, N) at points x, y (B,)."""
    col, row = (x + R) / DX, (R - y) / DX
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    fc, fr = col - c0, row - r0
    b = np.arange(len(images))
    return ((1 - fr) * (1 - fc) * images[b, r0, c0] + (1 - fr) * fc * images[b, r0, c0 + 1]
            + fr * (1 - fc) * images[b, r0 + 1, c0] + fr * fc * images[b, r0 + 1, c0 + 1])


# [1]
th1, th2 = rng.uniform(0, 2 * np.pi, (2, 2000))
img = render2(th1, th2)
(ex, ey), (tx, ty) = positions(th1, th2)
at_elbow, at_tip = sample(img, ex, ey), sample(img, tx, ty)
flat = img.reshape(len(img), -1).argmax(axis=1)
px, py = X.ravel()[flat], Y.ravel()[flat]
off = np.minimum(np.hypot(px - ex, py - ey), np.hypot(px - tx, py - ty))
print(f"[1] brightness at elbow min {at_elbow.min():.3f}, at tip min {at_tip.min():.3f}; brightest pixel to nearest "
      f"bob max {off.max():.3f} (pixel {DX:.3f})")
assert at_elbow.min() > 0.8 and at_tip.min() > 0.8 and off.max() < DX, "[1] bobs not where they should be"
d_mirror = np.abs(render2(-th1, -th2) - img[:, :, ::-1]).max()
d_period = np.abs(render2(th1 + 2 * np.pi, th2 - 2 * np.pi) - img).max()
d_rot = np.abs(render2(th1 + np.pi / 2, th2 + np.pi / 2) - np.rot90(img, axes=(1, 2))).max()
print(f"    mirror {d_mirror:.1e}, periodicity {d_period:.1e}, 90-deg rotation {d_rot:.1e}")
assert max(d_mirror, d_period, d_rot) < 1e-5, "[1] symmetry broken"

# [2]
s_chaos = np.array([2.0, 2.5, 0.0, 0.0])
drift = {}
for dt in (DT, DT / 2):
    traj = integrate(s_chaos, dt, int(round(100 / dt)))
    e = energy(traj)
    drift[dt] = np.abs(e - e[0]).max() / abs(e[0])
print(f"[2] E0 = {energy(s_chaos):.4f}; max relative energy drift over t = 100: dt = {DT} {drift[DT]:.1e}, "
      f"dt = {DT / 2} {drift[DT / 2]:.1e}, ratio {drift[DT] / drift[DT / 2]:.1f} (4th order: 16)")
assert drift[DT] < 1e-6 and 8 < drift[DT] / drift[DT / 2] < 32, "[2] energy not conserved at 4th order"

# [3]
for sign, name in ((+1, "slow (in phase)"), (-1, "fast (opposite)")):
    w_exact = np.sqrt(G / L1 * (2 - sign * np.sqrt(2)))
    amp, dt = 1e-3, 0.005
    n = int(round(20 * 2 * np.pi / w_exact / dt))
    traj = integrate([amp, sign * np.sqrt(2) * amp, 0, 0], dt, n)
    a, b = traj[:, 0], traj[:, 1]
    k = np.nonzero(np.sign(a[:-1]) != np.sign(a[1:]))[0]
    t_cross = (k + a[k] / (a[k] - a[k + 1])) * dt  # zero crossings, linearly interpolated
    w = np.pi / np.diff(t_cross).mean()
    leak = np.abs(b - sign * np.sqrt(2) * a).max() / amp
    print(f"[3] {name}: omega {w:.6f}, exact {w_exact:.6f} (rel. diff {abs(w / w_exact - 1):.1e}); "
          f"leak out of the mode {leak:.1e}")
    assert abs(w / w_exact - 1) < 1e-4 and leak < 1e-3, f"[3] {name} mode wrong"

# [4]
T, dt = 60, DT
sep = {}
for name, s in (("low energy", np.array([0.2, 0.2, 0, 0])), ("high energy", s_chaos)):
    pair = np.stack([s, s + np.array([1e-9, 0, 0, 0])])
    traj = integrate(pair, dt, int(round(T / dt)))
    sep[name] = np.linalg.norm(traj[:, 1] - traj[:, 0], axis=-1)
t = np.arange(len(sep["low energy"])) * dt
grow = (sep["high energy"] > 1e-8) & (sep["high energy"] < 1e-2)
lyap = np.polyfit(t[grow], np.log(sep["high energy"][grow]), 1)[0]
print(f"[4] separation at t = {T}: low energy {sep['low energy'][-1]:.1e}, high energy {sep['high energy'][-1]:.1e}; "
      f"high-energy growth rate (Lyapunov estimate) {lyap:.2f} per unit time")
assert sep["low energy"][-1] < 1e-6 and sep["high energy"][-1] > 1e-2, "[4] expected chaos only at high energy"

# ---- figure
fig = plt.figure(figsize=(16, 4.4))
gi = fig.add_gridspec(1, 4, left=0.02, right=0.42, bottom=0.14, top=0.8, wspace=0.06)
gp = fig.add_gridspec(1, 2, left=0.49, right=0.99, bottom=0.14, top=0.8, wspace=0.3)
traj = integrate(s_chaos, DT, 2000)
tip = np.stack(positions(traj[:, 0], traj[:, 1])[1], axis=-1)
for j, step in enumerate((0, 600, 1200, 1800)):
    a = fig.add_subplot(gi[j])
    a.imshow(render2(traj[step, 0], traj[step, 1])[0], cmap="gray", vmin=0, vmax=1, extent=(-R, R, -R, R))
    a.plot(tip[:step + 1, 0], tip[:step + 1, 1], color="#e67e22", lw=0.8, alpha=0.8)
    a.set(xticks=[], yticks=[], xlim=(-R, R), ylim=(-R, R), title=f"t = {step * DT:g}")
a = fig.add_subplot(gp[0])
for dt, col in ((DT, "#2a78d6"), (DT / 2, "#00a37a")):
    tr = integrate(s_chaos, dt, int(round(100 / dt)))
    e = energy(tr)
    a.semilogy(np.arange(len(e)) * dt, np.maximum(np.abs(e - e[0]) / abs(e[0]), 1e-16), color=col, lw=0.8,
               label=f"dt = {dt}")
a.set(xlabel="t", ylabel="|E(t) - E(0)| / |E(0)|", ylim=(1e-15, 1e-5),
      title=f"RK4 conserves energy (chaotic start); halving dt\ncuts the max error {drift[DT] / drift[DT / 2]:.0f}x "
            "(4th order: 16)")
a.legend(loc="lower right")
a.grid(alpha=0.3, which="both")
a = fig.add_subplot(gp[1])
for name, col in (("low energy", "#2a78d6"), ("high energy", "#c0392b")):
    a.semilogy(t, sep[name], color=col, lw=1.2, label=name)
a.set(xlabel="t", ylabel="separation of two starts 1e-9 apart", ylim=(1e-11, 10),
      title=f"chaos at high energy (growth rate ≈ {lyap:.1f});\nlow energy stays regular")
a.legend(loc="upper left")
a.grid(alpha=0.3, which="both")
fig.suptitle("Double pendulum D1: renderer and equations of motion (orange: path of the tip)", x=0.02, ha="left",
             fontsize=14)
fig.savefig(HERE / "figures" / "d1_double_pendulum.png", dpi=130)
print("wrote figures/d1_double_pendulum.png")
print("All D1 checks passed.")
