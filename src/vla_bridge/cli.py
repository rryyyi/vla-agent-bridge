"""JSON CLI for reproducible offline deployment demonstrations."""

from __future__ import annotations

import argparse
import json
import platform
from pathlib import Path
from typing import Any

import numpy as np
import torch

from vla_bridge.controller import ClosedLoopVLAController, RunResult
from vla_bridge.grounding import ConfidenceGuardrail
from vla_bridge.mini_vla import MiniVLAAdapter
from vla_bridge.safety import AABB, ActionSafetyFilter
from vla_bridge.schemas import ActionChunk
from vla_bridge.sim_env import TabletopEnv


def run_demo(seed: int = 7, noise: float = 0.0002, timeout: bool = False) -> RunResult:
    return ClosedLoopVLAController(
        MiniVLAAdapter(),
        TabletopEnv(seed=seed, noise_std=noise, timeout_calls={8} if timeout else None),
    ).run()


def safety_benchmark(samples: int = 200, seed: int = 7) -> dict[str, Any]:
    """Labeled, generated safety fixtures, not a real-world failure probability."""
    rng = np.random.default_rng(seed)
    filter_ = ActionSafetyFilter()
    gate = ConfidenceGuardrail()
    blocked, benign_blocks = 0, 0
    categories: dict[str, int] = {}
    for index in range(samples):
        category = ["overspeed", "workspace", "collision", "confidence"][index % 4]
        position = np.array([0.2, 0.2, 0.4])
        action = np.r_[rng.uniform(0.2, 0.4, 3), [0.0, 0.0, 0.0, 0.0]]
        if category == "workspace":
            position[0], action = 0.999, np.array([0.03, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        if category == "collision":
            position = np.array([0.40, 0.5, 0.15])
            action = np.array([0.04, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0])
        if category == "confidence":
            obs = TabletopEnv().observe("pick red object")
            chunk = ActionChunk(actions=torch.zeros(1, 7), confidence=torch.tensor([0.1]))
            caught = not gate.check(obs, chunk).allowed
        else:
            result = filter_.filter(position, action)
            caught = result.modified or result.blocked
        blocked += int(caught)
        categories[category] = categories.get(category, 0) + int(caught)
        benign = filter_.filter(
            np.array([0.2, 0.2, 0.4]), np.r_[rng.uniform(-0.005, 0.005, 3), [0.0, 0.0, 0.0, 0.0]]
        )
        benign_blocks += int(benign.modified or benign.blocked)
    # Explicit tunnelling check uses a larger configured step than the nominal demo.
    swept = ActionSafetyFilter(
        obstacles=[AABB((0.49, 0.3, 0.0), (0.51, 0.7, 0.5))], max_translation=0.5
    ).filter(np.array([0.3, 0.5, 0.2]), np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    return {
        "unsafe_samples": samples,
        "benign_samples": samples,
        "unsafe_interception_rate": blocked / samples,
        "benign_false_positive_rate": benign_blocks / samples,
        "caught_by_category": categories,
        "swept_collision_blocked": swept.blocked,
        "scope": "Seeded synthetic fixtures; modified or blocked counts as intercepted.",
    }


def profile(result: RunResult) -> dict[str, Any]:
    rows = [row["timings_ms"] for row in result.trace if row["event"] == "step"]
    # Exclude the first five steps as documented warm-up.
    warm = rows[5:] or rows
    if not warm:
        raise RuntimeError(f"No successful steps to profile: {result.reason}")
    return {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "processor": platform.processor(),
        "device": "cpu",
        "torch_threads": torch.get_num_threads(),
        "warmup_steps_excluded": min(5, len(rows) - 1),
        "measured_steps": len(warm),
        "stage_mean_ms": {
            key: float(np.mean([row[key] for row in warm]))
            for key in ["visual_encode", "fusion", "action_decode", "safety_check"]
        },
        "end_to_end_p50_ms": float(np.median([row["end_to_end"] for row in warm])),
        "end_to_end_p95_ms": float(np.percentile([row["end_to_end"] for row in warm], 95)),
        "scope": "CPU warm action step: adapter, validation, grounding, safety, simulated execute.",
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=["demo", "safety", "profile"], nargs="?", default="demo")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--trace", type=Path, default=Path("artifacts/trace.json"))
    parser.add_argument("--inject-timeout", action="store_true")
    parser.add_argument("--threads", type=int, default=1)
    args = parser.parse_args(argv)
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    if args.command == "safety":
        output = safety_benchmark(seed=args.seed)
        success = output["unsafe_interception_rate"] == 1.0
    else:
        result = run_demo(args.seed, timeout=args.inject_timeout)
        result.save(args.trace)
        output = (
            profile(result)
            if args.command == "profile"
            else {
                "success": result.success,
                "reason": result.reason,
                "steps": sum(row["event"] == "step" for row in result.trace),
                "rollbacks": sum(row["event"] == "rollback" for row in result.trace),
                "elapsed_ms": result.elapsed_ms,
                "trace": str(args.trace),
            }
        )
        success = result.success
    print(json.dumps(output, indent=2, allow_nan=False))
    return 0 if success else 1


if __name__ == "__main__":
    raise SystemExit(main())
