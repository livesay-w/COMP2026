"""Step 2: a small fully connected VAE for the 32 x 32 pendulum images of pendulum.py.

Encoder: 1024 -> 256 -> 64 -> (mu, log sigma^2), each of dimension d. Decoder: d -> 64 -> 256 -> 1024 pixel logits.
Loss per image = reconstruction + KL, the negative ELBO of Tuesday's notebook:
  reconstruction = binary cross-entropy between decoded pixels and the image, summed over pixels (pixel values are in
                   [0, 1]; for soft targets its minimum is the targets' own entropy, not 0);
  KL             = KL( N(mu, sigma^2) || N(0, 1) ), summed over latent dimensions. Kept per dimension: a dimension
                   with KL ~ 0 carries no information (the VAE has switched it off).
"""
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

PIXELS = 32 * 32


class VAE(nn.Module):
    def __init__(self, d):
        super().__init__()
        self.d = d
        self.enc = nn.Sequential(nn.Linear(PIXELS, 256), nn.ReLU(), nn.Linear(256, 64), nn.ReLU(), nn.Linear(64, 2 * d))
        self.dec = nn.Sequential(nn.Linear(d, 64), nn.ReLU(), nn.Linear(64, 256), nn.ReLU(), nn.Linear(256, PIXELS))

    def encode(self, x):
        """x (B, 32, 32) -> mu, log sigma^2, each (B, d)."""
        return self.enc(x.flatten(1)).chunk(2, dim=-1)

    def decode(self, z):
        """z (B, d) -> pixel logits (B, 32, 32). Images are sigmoid(logits)."""
        return self.dec(z).view(-1, 32, 32)

    def forward(self, x):
        mu, logvar = self.encode(x)
        z = mu + torch.exp(0.5 * logvar) * torch.randn_like(mu)  # reparameterisation trick
        return self.decode(z), mu, logvar


def loss_terms(model, x):
    """Per image: reconstruction (B,) and KL per latent dimension (B, d)."""
    logits, mu, logvar = model(x)
    rec = F.binary_cross_entropy_with_logits(logits, x, reduction="none").sum(dim=(1, 2))
    kl = 0.5 * (mu**2 + logvar.exp() - 1 - logvar)
    return rec, kl


def train(d, x_train, x_test, epochs, seed, batch=128, lr=1e-3, log_every=25):
    """Adam on the mean negative ELBO. Logs train and held-out reconstruction and total KL every log_every epochs."""
    torch.manual_seed(seed)
    model = VAE(d)
    opt = torch.optim.Adam(model.parameters(), lr=lr)
    history = {k: [] for k in ("epoch", "rec_train", "kl_train", "rec_test", "kl_test")}
    t0 = time.time()
    for epoch in range(epochs + 1):
        if epoch % log_every == 0:
            with torch.no_grad():
                (rt, kt), (rs, ks) = loss_terms(model, x_train), loss_terms(model, x_test)
            row = dict(epoch=epoch, rec_train=rt.mean().item(), kl_train=kt.sum(1).mean().item(),
                       rec_test=rs.mean().item(), kl_test=ks.sum(1).mean().item())
            for k, v in row.items():
                history[k].append(v)
            print(f"  d={d} epoch {epoch:4d}   rec train/test {row['rec_train']:8.2f} / {row['rec_test']:8.2f}   "
                  f"KL train/test {row['kl_train']:6.2f} / {row['kl_test']:6.2f}   ({time.time() - t0:.0f} s)", flush=True)
        if epoch == epochs:
            break
        for idx in torch.randperm(len(x_train)).split(batch):
            rec, kl = loss_terms(model, x_train[idx])
            loss = (rec + kl.sum(1)).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model, history
