# Local verification record

Environment: Windows 11, Python 3.14.4, PyTorch 2.11.0+cu128 running on CPU, one inference thread. No subagent tool was available; final review was an explicit author self-review, not independent review.

## Acceptance sequence

Executed in order:

1. `pytest -v`: **24 passed**, 2.29 seconds.
2. `python scripts/generate_visuals.py`: successful; all three requested images are genuine PNG files, nominal 220 DPI (PNG resolution encoding reads 219.9894).
3. `vla-bridge demo --inject-timeout --trace artifacts/trace.json`: success, 49 actions, one confirmed rollback, object placed.
4. `vla-bridge safety`: 200/200 unsafe fixtures corrected or blocked, 0/200 benign false positives, swept-segment test blocked.
5. `vla-bridge profile`: success; separate timing run, see generated assets/metrics.json for the measurements matching the shipped figures.

Additional checks: `ruff check src scripts tests` passed; `mypy src/vla_bridge` passed (nine package modules); `python -m build --no-isolation` produced sdist and wheel. Wheel archive inspected to confirm both checkpoint weights and training metadata are included. Initial build failed because the local wheel dependency was absent; installing wheel resolved it.

## Self-review findings addressed

- Unexpected actuator exceptions after partial motion now attempt restoration and halt, rather than skipping rollback. Regression observed RED before fix, then GREEN.
- A successful execution acknowledgement now verifies actual position/orientation readback, swept-path collision and tracking tolerance. Unsafe readback triggers restoration and halt. Regression observed RED before fix, then GREEN.
- False restoration acknowledgement is detected by snapshot comparison before any retry. Covered by a passing fault-injection test.
- Recovery comparisons use absolute tolerance with zero relative tolerance.
- Static checks and type annotations verified after formatting.

## Engineering decisions

- Work in the explicitly designated empty directory; there was no existing repository or branch to isolate.
- Synthetic behavior cloning and a packaged checkpoint make model use inspectable and runtime offline; capability is scoped to a fixed camera and placement goal.
- Grasp entry threshold is 3 cm, inside the simulator's 3.5 cm capture radius. Initial 2.3 cm threshold stalled because learned steady-state error was about 3 cm; three seeded convergence tests verify the correction.
- A safety filter blocks unsafe movement; lift sequencing supplies the obstacle-free route. The raw comparison explicitly disables both in a separate real-model ablation.
- Only timeouts are retried, after verified restoration; other execution faults restore and halt.

## Limits of local verification

Docker CLI is present but its daemon is not running; local image build/run was not executed. The CI workflow includes Docker build/run and Python 3.11–3.13 verification; those remote results are separate from this local record. Real hardware safety certification, robot IK/dynamics, free-form language generalization and real actuator driver deadlines are outside the implemented simulator and described in both READMEs.
