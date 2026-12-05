# VLA Agent Bridge Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox syntax for tracking.

**Goal:** Deliver the requested runnable offline VLA integration repository and push it to the specified remote.
**Architecture:** Synthetic-trained CNN/text/cross-attention policy; independently validated grounding; geometric safety filter; transactional simulated actuator; observable closed-loop phase controller.
**Tech Stack:** Python >=3.11, torch, numpy, pydantic>=2, matplotlib, pytest.
**Spec:** docs/superpowers/specs/2026-12-05-vla-bridge-design.md

## Global Constraints
- Preserve the user's module and image filenames; actual generated PNGs at 220 DPI.
- Runtime works offline on CPU. No fabricated measurements or hardware certification claims.
- Full type annotations, CLI entrypoint, Dockerfile, GitHub Actions and bilingual README.

## Review Focus
- NaN/Inf or invalid shape must fail at the boundary (task 1 tests).
- Collision tunnelling through an AABB must be blocked (task 2 tests).
- Partial execution timeout must restore before retry (task 3 tests).
- Failed restoration must stop the actuator (task 3 tests).
- Model predictions must change with image/text inputs (task 1 tests).

### Task 1: Schemas and policy
Files: pyproject.toml, src/vla_bridge/{__init__,schemas,mini_vla,adapters}.py, scripts/train_mini.py, tests/test_mini_vla.py.
Interfaces: model forward(images[B,3,64,64], tokens[B,L], states[B,7]) -> action[B,7], confidence[B], attention[B,8,8]. Adapter predict(observation) -> ActionChunk.
- [x] Write model/schema/adapter tests and run to observe missing implementation.
- [x] Implement validation, seeded model construction, CNN, cross-attention, heads, profiling and adapter templates.
- [x] Train and package synthetic checkpoint; run model tests.

### Task 2: Grounding and safety
Files: src/vla_bridge/{grounding,safety}.py, tests/test_safety.py.
Interfaces: ConfidenceGuardrail.check(observation, chunk, attention) -> GroundingResult; ActionSafetyFilter.filter(position, action, dt) -> SafetyResult.
- [x] Write tests for clipping, translation norm, rotation speed, swept collision, NaN rejection, low confidence and absent target; observe RED.
- [x] Implement geometric safety and independently detected target attention overlap.
- [x] Run safety tests and complete suite.

### Task 3: Simulator and closed loop
Files: src/vla_bridge/{sim_env,controller}.py, tests/test_controller.py.
Interfaces: TabletopEnv.observe(instruction), execute(action, timeout_s), snapshot(), restore(snapshot), emergency_stop(); controller.run(max_steps) -> RunResult with trace.
- [x] Write tests for seeded convergence, timeout recovery, retry exhaustion, failed recovery, noise and trace export; observe RED.
- [x] Implement phase machine, RGB renderer, grasp/release state, bounded execution, rollback and safe stop.
- [x] Run complete suite.

### Task 4: Delivery and verification
Files: src/vla_bridge/cli.py, scripts/generate_visuals.py, assets/*, README.md, README_ZH.md, Dockerfile, .github/workflows/ci.yml.
- [x] Add CLI smoke tests; observe RED; implement demo/safety/profile commands and trace output.
- [x] Generate figures using live inference and actual measured safety benchmark; save metrics JSON.
- [x] Write bilingual docs with architecture, embedded assets, timings, templates and limitations.
- [x] Review and run pytest -v, python scripts/generate_visuals.py, CLI demo/safety/profile sequentially.
- [x] Initialize/connect Git, commit and push without overwriting remote history.

## Execution ledger
- Empty designated workspace; implemented in place as requested; no existing branch to protect.
- Environment: Python 3.14.4 with all required libraries already installed; default torch CPU thread count 20, demo will explicitly select one thread.
- Initial GitHub HTTPS request timed out. Retry after local validation; never claim push without confirmation.
- Native session execution (no subagent tool available); final review completed as an explicit self-review, recorded in docs/verification.md.
- Acceptance: 24 tests passed; three genuine 220-DPI PNGs generated; all CLI commands passed; Ruff/mypy passed; wheel and sdist built with checkpoint confirmed.
- Remote: initial implementation commit bae2bce pushed to origin/main; remote SHA verified equal to local SHA. GitHub CI run 47501552387 queued at verification time.
