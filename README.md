<div align="center">

# vla-agent-bridge

**Production-Ready Engineering Bridge & Safety Guardrails for VLA Model Deployment**

A typed, inspectable path from multimodal model output to recoverable robot commands.

[![Python](https://img.shields.io/badge/Python-3.11%2B-3776AB?logo=python&logoColor=white)](pyproject.toml)
[![PyTorch](https://img.shields.io/badge/PyTorch-CPU%20Inference-EE4C2C?logo=pytorch&logoColor=white)](src/vla_bridge/mini_vla.py)
[![Embodied AI](https://img.shields.io/badge/Embodied_AI-Vision--Language--Action-8B5CF6)](src/vla_bridge/adapters.py)
[![Safety Verified](https://img.shields.io/badge/Safety_Verified-Synthetic_Tests-22C55E)](tests/test_safety.py)
[![Pytest](https://img.shields.io/badge/Pytest-Tested-0A9EDC?logo=pytest&logoColor=white)](tests)
[![Docker](https://img.shields.io/badge/Docker-CPU_Ready-2496ED?logo=docker&logoColor=white)](Dockerfile)
[![CI](https://github.com/rryyyi/vla-agent-bridge/actions/workflows/ci.yml/badge.svg)](https://github.com/rryyyi/vla-agent-bridge/actions/workflows/ci.yml)

[English](README.md) · [简体中文](README_ZH.md) · [Measured telemetry](assets/metrics.json) · [Execution trace](assets/demo_trace.json)

</div>

Bridge model inference and actuator control with explicit contracts, independent visual grounding, swept-path collision checks, and rollback before retry. The included **MiniVLA** performs genuine PyTorch inference from RGB, tokenized instructions and proprioception; its small synthetic-trained checkpoint ships with the package. No API key, GPU, checkpoint download or simulator service is needed after installation.

This repository is a runnable deployment engineering reference. The tagline describes its engineering direction; **the simulator and synthetic safety tests do not certify real-robot production safety**. Robot-specific IK, dynamics, collision geometry, uncertainty calibration and protective stops remain integration work.

## Closed-Loop VLA Deployment Architecture

```mermaid
flowchart LR
    S["Sensors<br/>RGB + Proprioception / PLC"] --> O["Validated Observation<br/>CHW RGB + aligned histories + instruction"]
    O --> V["VLA Adapter · PyTorch<br/>CNN + Tokens + Cross-Attention"]
    V --> G{"Grounding & Confidence Check<br/>target / attention / freshness / PLC"}
    G -->|verified| K{"Kinematic Safety Filter<br/>workspace / speed / swept collision"}
    K -->|safe delta| E["Actuator Execution<br/>bounded acknowledgement deadline"]
    E -->|readback| M["Phase Monitor<br/>pick → grasp → lift → transfer → place → release"]
    M --> S
    E -->|timeout or exception| R["Rollback<br/>restore + verify readback"]
    R -->|confirmed + timeout retry budget| E
    R -->|unconfirmed| H["Emergency Stop / Halt"]
    G -->|rejected| H
    K -->|blocked| H
    V -.-> T["JSON Trace + CPU Stage Timings"]
    E -.-> T
    R -.-> T
```

| Boundary | Contract | Failure behavior |
| :-- | :-- | :-- |
| Observation | CPU float RGB `[3,H,W]` in `[0,1]`, aligned joint `[T,7]` and PLC `[T,4]` histories, monotonic timestamp | Reject malformed/nonfinite data; gate stale data and PLC interlocks |
| Policy | Batch forward: image `[B,3,64,64]`, tokens `[B,L]`, current state `[B,7]` | Adapter returns validated `ActionChunk`; unavailable checkpoint fails explicitly |
| Action | `[K,7]`: `dx,dy,dz,droll,dpitch,dyaw,gripper`; metres, radians, gripper `[0,1]` | Replan after executing only the first action of each chunk |
| Grounding | Synthetic red-object detector + normalized model spatial attention overlap | Missing target, attention disagreement or confidence `<0.65` halts |
| Safety | XYZ workspace `[0,1] × [0,1] × [0.025,0.65] m`; translation norm `≤0.04 m`; rotation-vector norm `≤0.8 rad/s × dt` | Clip workspace/speed/gripper; block entire swept segment against tool-expanded AABBs |
| Actuator | `observe / execute(timeout_s) / snapshot / restore / emergency_stop` | Restore and verify after failure; only timeouts are retried; stop on recovery failure |

PLC columns are **ready, emergency-stop, attached, fault-code**; the simulator's state vector is Cartesian tool pose plus gripper, not actual revolute joint angles. A hardware adapter owns joint-to-tool conversion and camera calibration. The fault-code column is available to application-specific interlocks.

## Visual Demonstrations

### Safe 3D pick-and-place

![Actual VLA trajectory and unsafe model ablation](assets/vla_3d_trajectory.png)

Cyan is the executed safe loop, including a lift above the red exclusion volume. The dashed path is a **separate real-model ablation**, starting at the grasp point and directly requesting placement with both lift sequencing and collision filtering disabled. Four proposals in that ablation intersect the nominal guardrail. A geometric filter blocks dangerous movement; the phase machine supplies the traversable route.

### Inspectable visual grounding

![RGB observations with real cross-attention and independent target boxes](assets/visual_grounding_overlay.png)

Six RGB frames overlay the model's actual `8×8` text-to-vision attention. Boxes and keypoints come from an independent simulator color detector. Attention is diagnostic evidence and is checked for agreement; it is not proof that a real-world instruction was understood.

### Latency and convergence

![CPU stage latency, confidence and target distance](assets/latency_confidence_profile.png)

Measured on Windows 11, Intel Family 6 Model 198, Python 3.14.4, PyTorch 2.11.0, **CPU / one thread**. Five warm-up action steps excluded; the trace includes one injected partial-execution timeout. The shipped [metrics JSON](assets/metrics.json) contains exact measurements and environment metadata. Timings vary by machine and run; importing PyTorch and rendering observations are outside the warm action-step timer.

<!-- METRICS_START -->
| Measured item | Result |
| :-- | --: |
| Visual Encode, mean | 0.351 ms |
| Cross-Attention Fusion, mean | 0.200 ms |
| Action + Confidence Decode, mean | 0.114 ms |
| Grounding + Safety Check, mean | 0.351 ms |
| Warm action-step P50 / P95 | 1.206 / 1.377 ms |
| Guarded actions / confirmed rollbacks | 49 / 1 |
| Final object-to-goal error | 2.03 cm |
| Synthetic unsafe interception | 200 / 200 (100%) |
| Synthetic benign false positives | 0 / 200 (0%) |
<!-- METRICS_END -->

“Interception” counts either **safe correction or complete blocking**. The balanced fixture set contains overspeed, workspace escape, collision and low-confidence cases, 50 each; an additional tunnelling case checks full-segment intersection. These are reproducible test coverage numbers, not estimates of real-world accident rates. Confidence is trained visible-target validity and saturates near one in this simple scene; it is **not calibrated epistemic uncertainty**. Tool-to-placement-goal distance can increase during safe lift.

## Quick Start & Verification

```bash
git clone https://github.com/rryyyi/vla-agent-bridge.git
cd vla-agent-bridge
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell instead: .venv\Scripts\Activate.ps1

# CPU-only PyTorch (recommended for a small deployment):
python -m pip install torch --index-url https://download.pytorch.org/whl/cpu
python -m pip install -e ".[dev]"

# Run the requested acceptance sequence:
pytest -v
python scripts/generate_visuals.py
vla-bridge demo --inject-timeout --trace artifacts/trace.json
vla-bridge safety
vla-bridge profile
```

`python -m vla_bridge.cli demo` is equivalent to the installed entrypoint. CLI commands print structured JSON and return a nonzero exit code on failure. `--threads 1` is the default; the library does not globally change PyTorch threading. The simulator's runtime is offline; initial dependency installation still requires a package cache or internet.

Open the generated trajectory with `python -m webbrowser assets/vla_3d_trajectory.png`, or use `start assets\vla_3d_trajectory.png` on Windows. Every generator run recreates all three **220 DPI PNGs**, `assets/demo_trace.json` and `assets/metrics.json` from actual model inference.

```bash
# Container: CPU PyTorch, non-root user, packaged checkpoint
docker build -t vla-agent-bridge .
docker run --rm vla-agent-bridge
docker run --rm vla-agent-bridge safety
docker run --rm vla-agent-bridge profile

# Static checks and distributable package
ruff check src scripts tests
mypy src/vla_bridge
python -m build
```

To retain Docker traces, mount a writable directory at `/app/artifacts`. CI runs Python 3.11–3.13 tests, static checks, figure generation, all CLI demos and a Docker build/run; it uploads the generated artifacts. The static “Safety Verified” badge links to the synthetic tests, while the CI badge reflects actual GitHub execution status.

## How to Plug In Real VLA Models

Subclass `BaseVLAAdapter`; keep checkpoint-specific preprocessing and output conversion at the boundary. This ~20-line integration skeleton accepts an **already loaded backend**; it is intentionally not a claim that OpenVLA and Octo expose identical inference APIs.

```python
from collections.abc import Callable
import torch
from vla_bridge import ActionChunk, BaseVLAAdapter, MultiModalObservation

class CheckpointAdapter(BaseVLAAdapter):
    def __init__(self, infer: Callable, mean: torch.Tensor,
                 std: torch.Tensor) -> None:
        self.infer, self.mean, self.std = infer, mean, std

    @torch.inference_mode()
    def predict(self, observation: MultiModalObservation) -> ActionChunk:
        # Wrap OpenVLA.predict_action, Octo.sample_actions or a private model
        # in `infer` to return normalized [K,7] plus real confidence [K].
        normalized, confidence = self.infer(
            rgb=observation.rgb, instruction=observation.instruction,
            proprioception=observation.joints, plc=observation.plc,
        )
        actions = normalized.detach().cpu().float() * self.std + self.mean
        # Convert frame, rotation convention and absolute gripper HERE.
        return ActionChunk(actions=actions, confidence=confidence.detach().cpu())
```

Use this adapter with `ClosedLoopVLAController(adapter, actuator, safety=...)`. Executable injection templates `OpenVLAAdapter` and `QwenVLAdapter` are in [adapters.py](src/vla_bridge/adapters.py). For Qwen-VL, supply a trained action head or a strictly validated action decoder; generic free-form text must not be sent to an actuator. If your model provides no trustworthy confidence, supply a validated uncertainty/validity estimator rather than inventing a probability. Set `attention` only when a compatible spatial map exists; otherwise independent target detection still runs.

For hardware integration:

1. Replace the simulator detector with a calibrated detector/segmenter and verify 3D target association. The demo's red mask only understands synthetic RGB.
2. Map timestamps, joint histories, coordinate frames and normalization statistics explicitly. The demo model supports five short phase commands and a fixed placement goal `(0.78,0.62,0.045)`, not arbitrary instruction following.
3. Implement `Actuator` with a transport-enforced acknowledgement deadline. A Python timeout parameter alone cannot interrupt an uncooperative blocking hardware driver.
4. Implement `restore` as a validated compensating movement and verify actual robot/object readback. Restoring Python variables cannot undo real motion, a released object or a broken grasp. Halt when recovery cannot be confirmed.
5. Add robot-specific IK, self-collision, payload, dynamics, fault-code and certified emergency-stop constraints. The simulator uses kinematics, point/tool-radius collision geometry and bounded configuration noise, without contact dynamics.

## Model & Reproducibility

The model has three small CNN layers, 32-dimensional token embeddings, two-head cross-attention, learned positional tokens, a state-conditioned seven-channel action head and a separate confidence head. The action head predicts all seven channels; the closed-loop phase interlock overrides gripper state and holds motion for grasp/release. Spatial attention is supervised on simulator target cells. See [training metadata](src/vla_bridge/checkpoints/mini_vla.json).

```bash
# Optional: retrain the included policy from scratch, without downloads
python scripts/train_mini.py --steps 1400
pytest -v
python scripts/generate_visuals.py
```

Training uses seeded synthetic RGB and Cartesian demonstrations; seed 7, batch size 64, 1,400 updates. Fixed seeds support reproducibility on the same stack; PyTorch results are not promised bitwise identical across versions/platforms. The packaged checkpoint is included in wheels so installed demos work outside the source tree.

## Repository Map

```text
src/vla_bridge/
  schemas.py       # validated multimodal observations and action chunks
  adapters.py      # BaseVLAAdapter, OpenVLA and Qwen-VL templates
  mini_vla.py      # real PyTorch forward, attention and stage timings
  grounding.py     # independent detection, attention/confidence/PLC gates
  safety.py        # workspace, velocity and swept-AABB checks
  sim_env.py       # RGB, object attachment, seeded noise and partial timeouts
  controller.py    # phase monitor, bounded retry, verified rollback and traces
  cli.py           # demo / safety / profile
  checkpoints/     # synthetic-trained state_dict and training metadata
scripts/           # reproducible training and live inference figure generation
tests/             # model, safety, controller and CLI behavior
assets/            # generated figures, exact telemetry and full trace
```

Tests cover batched deterministic forward passes, input conditioning, schema failures, swept-path tunnelling, confidence and attention disagreement, seeded pick-and-place, partial execution recovery, retry exhaustion, failed recovery, unexpected actuator exceptions and JSON CLI output. **MIT licensed**, including the synthetic-trained checkpoint.
