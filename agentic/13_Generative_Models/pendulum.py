"""Step 1: images of a simple pendulum, for the VAE.

Natural units: rod length l = 1, g = 1, m = 1, so omega_0 = sqrt(g / l) = 1.
theta is measured from the downward vertical, counter-clockwise positive: the bob is at (sin theta, -cos theta), y up.

Image: N x N pixels covering [-R, R]^2 (units of l), row 0 at the top (y = +R), so plt.imshow shows it the right way up.
Rod: Gaussian profile (width ROD_W) around the segment pivot -> bob, peak 0.5. Bob: Gaussian blob (width BOB_W), peak 1.
Pixel value = max(rod, bob), in [0, 1]. Smooth on purpose: no hard edges for the VAE's decoder to struggle with.
"""
import numpy as np

N, R = 32, 1.25          # pixels per side; half-width of the image in units of l (pixel spacing 2R/(N-1) = 0.08)
ROD_W, BOB_W = 0.07, 0.15

_ys = np.linspace(R, -R, N)            # row i -> y = _ys[i] (top row is +R)
_xs = np.linspace(-R, R, N)            # column j -> x = _xs[j]
Y, X = np.meshgrid(_ys, _xs, indexing="ij")


def render(theta):
    """Images (B, N, N) float32 of the pendulum at angles theta (B,)."""
    theta = np.atleast_1d(np.asarray(theta, dtype=float))
    bx, by = np.sin(theta)[:, None, None], -np.cos(theta)[:, None, None]
    # Nearest point of the segment pivot -> bob: parameter t in [0, 1] along it (|bob| = 1, so no normalisation).
    t = np.clip(X * bx + Y * by, 0.0, 1.0)
    rod = 0.5 * np.exp(-((X - t * bx) ** 2 + (Y - t * by) ** 2) / (2 * ROD_W**2))
    bob = np.exp(-((X - bx) ** 2 + (Y - by) ** 2) / (2 * BOB_W**2))
    return np.maximum(rod, bob).astype(np.float32)


def dataset(n, seed):
    """n images at angles drawn uniformly from [0, 2 pi). Returns (theta (n,), images (n, N, N)). Rendered in chunks
    to keep the (chunk, N, N) temporaries small."""
    theta = np.random.default_rng(seed).uniform(0, 2 * np.pi, n)
    return theta, np.concatenate([render(theta[i:i + 2000]) for i in range(0, n, 2000)])


def centroid_angle(images):
    """Angle of the brightness-weighted centroid of each image, in the convention above. The rod and bob are symmetric
    about the rod's line, so in the continuum this is exactly theta; the pixel grid makes it approximate."""
    w = images.sum(axis=(1, 2))
    cx, cy = (images * X).sum(axis=(1, 2)) / w, (images * Y).sum(axis=(1, 2)) / w
    return np.arctan2(cx, -cy)
