"""Step 5: train the coordinate networks B1 (x, y, cos theta, sin theta) and B2 (rod frame u, v) on the 8 training
images, 3 seeds each, with the same training loop and step count as model A (models.train).

Each model is saved to runs/model_<name>_seed<s>.pt (the checkpoint chosen on the validation angles) and skipped when
rerun. Run (miniconda base): python -u step5.py > runs/step5.log   (~30 min: B1 ~7 min per seed, B2 ~3 min)
"""
from pathlib import Path

import torch

from models import ModelB1, ModelB2, train

RUNS = Path(__file__).parent / "runs"
STEPS = 20000
SEEDS = (0, 1, 2)

if __name__ == "__main__":
    for name, make in (("b2", ModelB2), ("b1", ModelB1)):
        for seed in SEEDS:
            out = RUNS / f"model_{name}_seed{seed}.pt"
            if out.exists():
                print(f"{name} seed {seed}: already trained ({out.name})")
                continue
            print(f"{name} seed {seed}: training {STEPS} steps", flush=True)
            model, hist = train(make, STEPS, seed, eval_every=1000)
            torch.save({"state_dict": model.state_dict(), "history": hist, "steps": STEPS}, out)
            print(f"  best validation checkpoint at step {hist['best_step']}; saved {out.name}", flush=True)
