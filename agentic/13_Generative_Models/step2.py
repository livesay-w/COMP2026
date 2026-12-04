"""Step 2: train the VAE on single pendulum frames with latent dimension d = 1, 2, 3.

Data: 10k training images (seed 0) and 2k held-out images (seed 1), regenerated from pendulum.dataset. The VAE never
sees theta. Each model is saved to runs/vae_d<d>.pt and skipped when rerun.

Run (miniconda base): python -u step2.py > runs/step2.log
"""
from pathlib import Path

import torch

from pendulum import dataset
from vae import train

RUNS = Path(__file__).parent / "runs"
RUNS.mkdir(exist_ok=True)
EPOCHS = 200
N_TRAIN, N_TEST = 10_000, 2_000


def data():
    (_, x_train), (_, x_test) = dataset(N_TRAIN, seed=0), dataset(N_TEST, seed=1)
    return torch.from_numpy(x_train), torch.from_numpy(x_test)


if __name__ == "__main__":
    x_train, x_test = data()
    for d in (1, 2, 3):
        out = RUNS / f"vae_d{d}.pt"
        if out.exists():
            print(f"d={d}: already trained ({out.name})")
            continue
        print(f"d={d}: training {EPOCHS} epochs", flush=True)
        model, history = train(d, x_train, x_test, EPOCHS, seed=10 + d)
        torch.save({"d": d, "state_dict": model.state_dict(), "history": history, "epochs": EPOCHS}, out)
        print(f"  saved {out.name}", flush=True)
