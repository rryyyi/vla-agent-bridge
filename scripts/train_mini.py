"""Reproducible synthetic behavior cloning. No downloads or external training data."""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from vla_bridge.mini_vla import CHECKPOINT, MiniVLAModel, tokenize
from vla_bridge.sim_env import render_scene


def train(steps: int = 1400, seed: int = 7) -> dict[str, object]:
    torch.set_num_threads(1)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    model = MiniVLAModel(seed)
    optimizer = torch.optim.AdamW(model.parameters(), lr=0.002)
    phases = ["pick", "lift", "transfer", "place", "release"]
    token_table = tokenize([f"{p} red object" for p in phases])
    batch = 64
    start = time.perf_counter()
    losses: list[float] = []
    for step in range(steps):
        phase = rng.integers(0, 5, batch)
        xyz = rng.uniform([0.12, 0.15, 0.04], [0.88, 0.85, 0.5], (batch, 3))
        target = rng.uniform([0.18, 0.2, 0.045], [0.82, 0.8, 0.045], (batch, 3))
        # Near-target examples make steady-state accuracy observable during training.
        near = rng.random(batch) < 0.35
        xyz[near, :2] = target[near, :2] + rng.normal(0.0, 0.03, (int(near.sum()), 2))
        goal = np.array([0.78, 0.62, 0.045])
        images = torch.stack([render_scene(t, p, goal) for t, p in zip(target, xyz)])
        valid = rng.random(batch) > 0.08
        images[~torch.tensor(valid)] = 0.0
        desired = target.copy()
        desired[phase == 1, :2] = xyz[phase == 1, :2]
        desired[(phase == 1) | (phase == 2), 2] = 0.42
        desired[phase >= 2, :2] = goal[:2]
        desired[phase >= 3, 2] = goal[2]
        delta = desired - xyz
        translation = 0.06 * np.tanh(delta * 12.0)
        grip = ((phase >= 1) & (phase <= 3)).astype(float)
        labels = torch.tensor(np.c_[translation, np.zeros((batch, 3)), grip], dtype=torch.float32)
        state = torch.tensor(
            np.c_[xyz, np.zeros((batch, 3)), rng.random(batch)], dtype=torch.float32
        )
        actions, confidence, attention = model(images, token_table[phase], state)
        valid_t = torch.tensor(valid)
        action_loss = F.mse_loss(actions[valid_t, :3] / 0.06, labels[valid_t, :3] / 0.06)
        action_loss += F.mse_loss(actions[:, 3:6] / 0.1, labels[:, 3:6])
        action_loss += F.binary_cross_entropy(actions[:, 6], labels[:, 6]) * 0.2
        confidence_loss = F.binary_cross_entropy(confidence, valid_t.float())
        # Supervise spatial attention with the simulator's calibrated target cell.
        cells_x = torch.tensor(np.clip(target[:, 0] * 8, 0, 7).astype(int))
        cells_y = torch.tensor(np.clip((1 - target[:, 1]) * 8, 0, 7).astype(int))
        attn_loss = (
            -attention[torch.arange(batch)[valid_t], cells_y[valid_t], cells_x[valid_t]]
            .clamp_min(1e-7)
            .log()
            .mean()
        )
        loss = action_loss + 0.15 * confidence_loss + 0.12 * attn_loss
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        losses.append(float(loss.detach()))
        if (step + 1) % 200 == 0:
            print(f"step {step + 1}/{steps} loss={np.mean(losses[-100:]):.4f}", flush=True)
    CHECKPOINT.parent.mkdir(parents=True, exist_ok=True)
    torch.save(model.eval().state_dict(), CHECKPOINT)
    metadata = {
        "seed": seed,
        "steps": steps,
        "batch_size": batch,
        "training_seconds": time.perf_counter() - start,
        "last_100_mean_loss": float(np.mean(losses[-100:])),
        "scope": "Synthetic fixed-camera tabletop; fixed placement goal (0.78,0.62,0.045).",
        "confidence": "Synthetic visible-target validity; not calibrated epistemic uncertainty.",
    }
    CHECKPOINT.with_suffix(".json").write_text(json.dumps(metadata, indent=2) + "\n")
    print(json.dumps(metadata, indent=2))
    return metadata


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--steps", type=int, default=1400)
    args = parser.parse_args()
    train(args.steps)
