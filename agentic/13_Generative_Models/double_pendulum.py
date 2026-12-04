"""Double pendulum: images at any (theta1, theta2), and the equations of motion.

Natural units: m1 = m2 = 1, g = 1, and l1 = l2 = 1/2, so the full reach l1 + l2 = 1 matches the single pendulum's image
scale (same 32 x 32 grid over [-1.25, 1.25]^2 as pendulum.py). Both angles from the downward vertical, CCW positive:
  elbow = l1 (sin theta1, -cos theta1),   tip = elbow + l2 (sin theta2, -cos theta2).

Image: two rods (Gaussian profile, peak 0.5, width ROD_W) and two bobs (Gaussian, peak 1, width BOB_W2, smaller than
the single pendulum's because the rods are half as long). Pixel value = maximum of the four.

Dynamics (Lagrangian, point masses on massless rods), with d = theta1 - theta2:
  [(m1+m2) l1^2       m2 l1 l2 cos d] [a1]   [-m2 l1 l2 sin d  w2^2 - (m1+m2) g l1 sin theta1]
  [m2 l1 l2 cos d     m2 l2^2       ] [a2] = [ m2 l1 l2 sin d  w1^2 -  m2 g l2 sin theta2     ]
  E = (m1+m2) l1^2 w1^2 / 2 + m2 l2^2 w2^2 / 2 + m2 l1 l2 w1 w2 cos d - (m1+m2) g l1 cos theta1 - m2 g l2 cos theta2.
Integrated with fixed-step RK4. State s = (theta1, theta2, w1, w2), any leading batch shape.
"""
import numpy as np

from pendulum import N, R, ROD_W, X, Y

L1 = L2 = 0.5
M1 = M2 = 1.0
G = 1.0
BOB_W2 = 0.1


def positions(th1, th2):
    """Elbow and tip positions, each (x, y) arrays of the input shape."""
    ex, ey = L1 * np.sin(th1), -L1 * np.cos(th1)
    return (ex, ey), (ex + L2 * np.sin(th2), ey - L2 * np.cos(th2))


def _rod(ax, ay, bx, by, length):
    """Gaussian profile (peak 1) around the segment a -> b, on the pixel grid. a, b: (B, 1, 1)."""
    dx, dy = bx - ax, by - ay
    t = np.clip(((X - ax) * dx + (Y - ay) * dy) / length**2, 0.0, 1.0)
    return np.exp(-((X - ax - t * dx) ** 2 + (Y - ay - t * dy) ** 2) / (2 * ROD_W**2))


def _bob(bx, by):
    return np.exp(-((X - bx) ** 2 + (Y - by) ** 2) / (2 * BOB_W2**2))


def render2(th1, th2):
    """Images (B, N, N) float32 at angle pairs th1, th2 (B,)."""
    th1 = np.atleast_1d(np.asarray(th1, dtype=float))[:, None, None]
    th2 = np.atleast_1d(np.asarray(th2, dtype=float))[:, None, None]
    (ex, ey), (tx, ty) = positions(th1, th2)
    zero = np.zeros_like(ex)
    rods = 0.5 * np.maximum(_rod(zero, zero, ex, ey, L1), _rod(ex, ey, tx, ty, L2))
    return np.maximum(rods, np.maximum(_bob(ex, ey), _bob(tx, ty))).astype(np.float32)


def energy(s):
    th1, th2, w1, w2 = np.moveaxis(s, -1, 0)
    d = th1 - th2
    kin = 0.5 * (M1 + M2) * L1**2 * w1**2 + 0.5 * M2 * L2**2 * w2**2 + M2 * L1 * L2 * w1 * w2 * np.cos(d)
    return kin - (M1 + M2) * G * L1 * np.cos(th1) - M2 * G * L2 * np.cos(th2)


def deriv(s):
    """ds/dt: solves the 2 x 2 mass-matrix system above for the angular accelerations (Cramer's rule)."""
    th1, th2, w1, w2 = np.moveaxis(s, -1, 0)
    d = th1 - th2
    m11, m12, m22 = (M1 + M2) * L1**2, M2 * L1 * L2 * np.cos(d), M2 * L2**2
    r1 = -M2 * L1 * L2 * np.sin(d) * w2**2 - (M1 + M2) * G * L1 * np.sin(th1)
    r2 = M2 * L1 * L2 * np.sin(d) * w1**2 - M2 * G * L2 * np.sin(th2)
    det = m11 * m22 - m12**2  # = l1^2 l2^2 m2 (m1 + m2 sin^2 d) > 0: never singular
    return np.stack([w1, w2, (r1 * m22 - m12 * r2) / det, (m11 * r2 - m12 * r1) / det], axis=-1)


def integrate(s0, dt, n_steps):
    """RK4 from state s0 (..., 4). Returns the trajectory (n_steps + 1, ..., 4), including s0."""
    s = np.asarray(s0, dtype=float)
    out = [s]
    for _ in range(n_steps):
        k1 = deriv(s)
        k2 = deriv(s + 0.5 * dt * k1)
        k3 = deriv(s + 0.5 * dt * k2)
        k4 = deriv(s + dt * k3)
        s = s + dt / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        out.append(s)
    return np.stack(out)
