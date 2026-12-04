"""Steps 4-5: conditional generators theta -> image, trained on the 8 images of task.train_set() only.

Model A (step 4): MLP from (cos theta, sin theta) to all 32 x 32 pixel logits at once. The (cos, sin) input makes
theta and theta + 2 pi the same input, so the output is periodic by construction.
Model B1 (step 5): coordinate network. One MLP, shared by every pixel, maps (x, y, cos theta, sin theta) to that
pixel's logit. It can learn what a bob looks like once, but must discover by itself how theta moves it.
Model B2 (step 5): coordinate network in the rod's frame. The MLP sees only (u, v) = R(-theta) (x, y):
  u = x sin theta - y cos theta  (along the rod: pivot at u = 0, bob at u = 1),
  v = x cos theta + y sin theta  (across the rod).
  This builds in one piece of physics: the pendulum is rigid and theta rotates it. It is not told what the pendulum
  looks like (rod, bob, widths, brightness): that is learned from the 8 images, which in this frame are 8 views of the
  same shape.
Loss: binary cross-entropy between sigmoid(logits) and the (soft) training pixels, summed over pixels, as in step 2.
Training: Adam, full batch (all 8 images). Every EVAL_EVERY steps the model is scored on task.val_angles(); the
checkpoint with the highest validation pass fraction (ties: lower validation MSE) is kept. The test grid is never used.
"""
import copy
import time

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from pendulum import X, Y
from task import evaluate, train_set, val_angles

PIXELS = 32 * 32
_XY = torch.from_numpy(np.stack([X.ravel(), Y.ravel()], axis=-1)).float()  # (1024, 2) pixel positions, row-major


def angle_features(theta):
    """theta (B,) radians -> (B, 2) float32 tensor (cos theta, sin theta)."""
    theta = torch.as_tensor(np.asarray(theta), dtype=torch.float32)
    return torch.stack([torch.cos(theta), torch.sin(theta)], dim=-1)


class ModelA(nn.Module):
    def __init__(self, width=256):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(2, width), nn.SiLU(), nn.Linear(width, width), nn.SiLU(),
                                 nn.Linear(width, PIXELS))

    def forward(self, theta):
        """theta (B,) -> pixel logits (B, 32, 32)."""
        return self.net(angle_features(theta)).view(-1, 32, 32)


class CoordNet(nn.Module):
    """Per-pixel MLP: features (B, 1024, n_in) -> logits (B, 32, 32). Subclasses define features(theta)."""

    def __init__(self, n_in, width=128, depth=3):
        super().__init__()
        layers, d = [], n_in
        for _ in range(depth):
            layers += [nn.Linear(d, width), nn.SiLU()]
            d = width
        self.net = nn.Sequential(*layers, nn.Linear(d, 1))

    def forward(self, theta):
        return self.net(self.features(theta)).view(-1, 32, 32)


class ModelB1(CoordNet):
    def __init__(self):
        super().__init__(4)

    def features(self, theta):
        """(x, y, cos theta, sin theta) for every pixel: (B, 1024, 4)."""
        a = angle_features(theta)
        return torch.cat([_XY.expand(len(a), -1, -1), a[:, None, :].expand(-1, PIXELS, -1)], dim=-1)


class ModelB2(CoordNet):
    def __init__(self):
        super().__init__(2)

    def features(self, theta):
        """(u, v), the pixel's position in the rod's frame, for every pixel: (B, 1024, 2)."""
        c, s = angle_features(theta)[:, :, None].unbind(1)  # each (B, 1)
        x, y = _XY[:, 0], _XY[:, 1]
        return torch.stack([x * s - y * c, x * c + y * s], dim=-1)


def as_generator(model, chunk=200):
    """Wrap a model as the numpy function theta -> images that task.evaluate expects (in chunks of angles, to keep
    the coordinate networks' (chunk, 1024, width) activations small)."""
    def generate(theta):
        theta = np.atleast_1d(theta)
        with torch.no_grad():
            return np.concatenate([torch.sigmoid(model(theta[i:i + chunk])).numpy()
                                   for i in range(0, len(theta), chunk)])
    return generate


def train(make_model, steps, seed, lr=1e-3, eval_every=250):
    """Build make_model() under torch seed `seed` and fit it to the 8 training images.
    Returns (best model by validation, history)."""
    torch.manual_seed(seed)
    model = make_model()
    theta, x = train_set()
    x = torch.from_numpy(x)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    hist = {k: [] for k in ("step", "train_bce", "train_mse", "val_pass", "val_mse")}
    best, best_key = None, None
    t0 = time.time()
    for step in range(steps + 1):
        if step % eval_every == 0:
            model.eval()
            with torch.no_grad():
                out = model(theta)
                bce = F.binary_cross_entropy_with_logits(out, x, reduction="none").sum((1, 2)).mean().item()
                mse = ((torch.sigmoid(out) - x) ** 2).mean().item()
            v = evaluate(as_generator(model), val_angles())
            row = dict(step=step, train_bce=bce, train_mse=mse, val_pass=float(v["passed"].mean()), val_mse=float(v["mse"].mean()))
            for k, val in row.items():
                hist[k].append(val)
            key = (row["val_pass"], -row["val_mse"])
            if best_key is None or key > best_key:
                best, best_key = copy.deepcopy(model.state_dict()), key
                hist["best_step"] = step
            print(f"  step {step:5d}  train BCE {bce:8.3f}  train MSE {mse:.2e}  val pass {row['val_pass']:.3f}  "
                  f"val MSE {row['val_mse']:.5f}  ({time.time() - t0:.0f} s)", flush=True)
            model.train()
        if step == steps:
            break
        loss = F.binary_cross_entropy_with_logits(model(theta), x, reduction="none").sum((1, 2)).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
    model.load_state_dict(best)
    model.eval()
    return model, hist
