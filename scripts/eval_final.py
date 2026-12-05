"""Evaluate a finished run's final checkpoint on the MNIST test split."""
import argparse, json, sys
from pathlib import Path
import torch
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from microtrain.checkpoint import tensor_identity
from microtrain.config import TrainConfig
from microtrain.data import MnistData
from microtrain.model import build_model

ap = argparse.ArgumentParser()
ap.add_argument("--run-dir", required=True)
ap.add_argument("--data", required=True)
ap.add_argument("--limit-train", type=int, default=20000)
ap.add_argument("--step-batch", type=int, default=128)
ap.add_argument("--micro-batch", type=int, default=8)
ap.add_argument("--steps", type=int, default=20)
ap.add_argument("--lr", type=float, default=0.05)
a = ap.parse_args()
cfg = TrainConfig(data_path=a.data, limit_train=a.limit_train, step_batch=a.step_batch,
                  micro_batch=a.micro_batch, total_steps=a.steps, lr=a.lr,
                  model_seed=0, data_seed=1234)
from microtrain.checkpoint import CheckpointStore
store = CheckpointStore(Path(a.run_dir) / "ckpt" / cfg.fingerprint(), cfg.fingerprint(),
                        allow_midstep=True, durability="flush")
cp, info = store.load(cfg)
assert cp is not None and cp.step == cfg.total_steps, (cp and cp.step, info)
model = build_model(cfg.model_seed)
with torch.no_grad():
    for n, p in model.named_parameters():
        p.copy_(cp.params[n])
data = MnistData(a.data, seed=cfg.data_seed, limit_train=cfg.limit_train)
x = torch.from_numpy(data.x_test); y = torch.from_numpy(data.y_test)
acc = (model(x).argmax(1) == y).float().mean().item()
out = {"test_accuracy": round(acc, 4), "steps": cp.step,
       "params_sha": tensor_identity(cp.params)[:16],
       "momentum_sha": tensor_identity(cp.momentum)[:16], "load": info}
print(json.dumps(out, indent=2))
