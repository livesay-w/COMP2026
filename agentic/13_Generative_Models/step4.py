"""Step 4: train Model A (MLP, (cos theta, sin theta) -> image) on the 8 training images, 3 seeds.

Each model is saved to runs/model_a_seed<s>.pt (the checkpoint chosen on the validation angles) and skipped when rerun.
Run (miniconda base): python -u step4.py > runs/step4.log
"""
from pathlib import Path

import torch

from models import ModelA, train

RUNS = Path(__file__).parent / "runs"
STEPS = 20000
SEEDS = (0, 1, 2)

if __name__ == "__main__":
    for seed in SEEDS:
        out = RUNS / f"model_a_seed{seed}.pt"
        if out.exists():
            print(f"seed {seed}: already trained ({out.name})")
            continue
        print(f"seed {seed}: training {STEPS} steps", flush=True)
        model, hist = train(ModelA, STEPS, seed, eval_every=1000)
        torch.save({"state_dict": model.state_dict(), "history": hist, "steps": STEPS}, out)
        print(f"  best validation checkpoint at step {hist['best_step']}; saved {out.name}", flush=True)
