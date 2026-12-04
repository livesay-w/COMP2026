"""Step 3: the task, its metrics and two cheating baselines.

Task: from 8 training images (theta = 0, 45, ..., 315 deg) generate the image at any input angle theta.
Natural units as in pendulum.py: l = g = m = 1; theta from the downward vertical, CCW positive; bob at (sin, -cos).

Rules that keep it honest:
  - A model gets train_set() and nothing else. It is judged as a function generate(theta (B,)) -> images (B, N, N).
  - The test angles (k + 1/2) * 0.1 deg never coincide with a training angle. True test images are rendered inside
    evaluate() and never handed to the model.
  - Any tuning (architecture, epochs, learning rate) uses val_angles(), never the test grid.

Metrics, per generated image (the pivot is at the origin, so a real bob sits on the unit circle):
  profile    brightness sampled around the unit circle (3600 points, bilinear between pixels)
  angle_err  angle of the bob, from the profile near its maximum (bob_angle), vs theta (deg). NOT the step-1 centroid: the centroid of a cross-fade of
             two neighbours points between them, so it would be fooled (kept as centroid_err, for comparison).
  bob_peak   the profile's maximum: about 1 for one real bob at distance 1; about 0.5 for two half-bright ghosts.
  n_blobs    number of separate arcs of the circle brighter than BLOB_THRESH: 1 for a real pendulum.
  mse        mean squared pixel error vs the true image.
  passed     angle_err < MAX_ANGLE_ERR and bob_peak > MIN_BOB_PEAK and n_blobs == 1.
"""
import numpy as np

from pendulum import N, R, centroid_angle, render

TRAIN_DEG = np.arange(0, 360, 45)
N_TEST = 3600
N_CIRCLE = 3600                                  # points on the unit circle for the profile
BLOB_THRESH, MIN_BOB_PEAK, MAX_ANGLE_ERR = 0.25, 0.8, 2.0
PEAK_WINDOW = 20.0                               # deg either side of the profile maximum, for bob_angle
_DX = 2 * R / (N - 1)                            # pixel spacing
_PHI = np.linspace(0, 2 * np.pi, N_CIRCLE, endpoint=False)


def train_set():
    """The only data a model may see: (theta (8,), images (8, N, N))."""
    theta = np.radians(TRAIN_DEG)
    return theta, render(theta)


def test_angles():
    """3600 angles, 0.1 deg apart, offset by half a step so that none is a training angle."""
    return np.radians((np.arange(N_TEST) + 0.5) * 360 / N_TEST)


def val_angles():
    """360 random angles for tuning in steps 4-5 (a different set from the test grid)."""
    return np.random.default_rng(2).uniform(0, 2 * np.pi, 360)


def wrap_deg(a):
    """Angle difference in degrees, wrapped into (-180, 180]."""
    return np.degrees(np.angle(np.exp(1j * np.radians(a))))


def circle_profile(images):
    """Brightness at the points (sin phi, -cos phi) of the unit circle, (B, N_CIRCLE). Bilinear interpolation."""
    col = (np.sin(_PHI) + R) / _DX               # x -> column, fractional
    row = (R + np.cos(_PHI)) / _DX               # y = -cos phi -> row (row 0 is y = +R)
    c0, r0 = np.floor(col).astype(int), np.floor(row).astype(int)
    fc, fr = col - c0, row - r0
    im = images
    return ((1 - fr) * (1 - fc) * im[:, r0, c0] + (1 - fr) * fc * im[:, r0, c0 + 1]
            + fr * (1 - fc) * im[:, r0 + 1, c0] + fr * fc * im[:, r0 + 1, c0 + 1])


def bob_angle(profile):
    """Brightness-weighted mean angle of the profile within +-PEAK_WINDOW of its maximum, (B,) radians. The bare argmax
    is biased toward pixel centres by the bilinear interpolation (up to 3 deg on true images); the window keeps out a
    second ghost 45 deg away."""
    dphi = np.angle(np.exp(1j * (_PHI[None, :] - _PHI[profile.argmax(axis=1)][:, None])))
    w = profile * (np.abs(dphi) < np.radians(PEAK_WINDOW))
    return np.angle((w * np.exp(1j * _PHI)).sum(axis=1))


def count_blobs(profile):
    """Number of separate arcs above BLOB_THRESH, counting around the circle (so an arc across phi = 0 counts once)."""
    above = profile > BLOB_THRESH
    return np.sum(above & ~np.roll(above, 1, axis=1), axis=1)


def evaluate(generate, theta):
    """Score generate(theta) against the true images. Returns a dict of per-angle arrays."""
    images = np.asarray(generate(theta), dtype=np.float64)
    truth = render(theta)
    prof = circle_profile(images)
    angle_err = np.abs(wrap_deg(np.degrees(bob_angle(prof) - theta)))
    out = dict(
        angle_err=angle_err,
        centroid_err=np.abs(wrap_deg(np.degrees(centroid_angle(images) - theta))),
        bob_peak=prof.max(axis=1),
        n_blobs=count_blobs(prof),
        mse=((images - truth) ** 2).mean(axis=(1, 2)),
    )
    out["passed"] = (out["angle_err"] < MAX_ANGLE_ERR) & (out["bob_peak"] > MIN_BOB_PEAK) & (out["n_blobs"] == 1)
    return out


# ---- the two cheating baselines: they use only the 8 training images

def _neighbours(theta):
    """Index of the training angle at or below theta, the one above, and the fraction w in [0, 1) between them."""
    s = (np.mod(np.degrees(theta), 360)) / 45.0
    k = np.floor(s).astype(int) % 8
    return k, (k + 1) % 8, s - np.floor(s)


def nearest(theta):
    """The training image whose angle is closest to theta."""
    k, k1, w = _neighbours(theta)
    return train_set()[1][np.where(w < 0.5, k, k1)]


def crossfade(theta):
    """Linear blend (1 - w) * image_below + w * image_above of the two neighbouring training images."""
    k, k1, w = _neighbours(theta)
    imgs = train_set()[1]
    return (1 - w)[:, None, None] * imgs[k] + w[:, None, None] * imgs[k1]
