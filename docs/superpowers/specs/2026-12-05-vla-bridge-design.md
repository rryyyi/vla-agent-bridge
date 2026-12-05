# VLA Agent Bridge design

## Intent and constraints
Implement the user's specified Python 3.11+ / PyTorch / NumPy / Pydantic v2 / Matplotlib project in the designated empty directory, offline at runtime. Build an executable engineering reference, not a hardware safety certification. Deliver actual inference, pick/place, bounded retries, rollback, traces, tests, bilingual documentation, Docker/CI, and three real 220-DPI figures. Push to the requested GitHub repository if reachable and authenticated.

## Approach
Use a tiny CNN, token embeddings, cross-attention and continuous action/confidence heads, trained reproducibly on synthetic orthographic tabletop demonstrations. Ship the small checkpoint as package data. Independent color-based grounding verifies the synthetic red target against the model attention; it is explicitly a simulator detector, replaceable for hardware. Use an explicit state machine to sequence approach, grasp, lift, transfer, place and release; the network predicts Cartesian motion within each phase. A deterministic geometric filter clips workspace, translation norm, angular velocity and gripper, and blocks swept segments intersecting expanded AABBs. A raised transit waypoint provides a clear path above the obstacle, without pretending a safety filter is a motion planner.

Alternatives: random network plus hidden scripted motion would misrepresent model capability; downloading a foundation model violates offline lightweight requirements. Full rigid-body dynamics and robot IK require a robot-specific model and exceed a Cartesian educational simulator.

## Contracts
MultiModalObservation validates finite CPU RGB [3,H,W] in [0,1], matching [T,7] joint and [T,4] PLC histories and nonempty text. ActionChunk validates finite [K,7] deltas in metres/radians, [K] probabilities. Adapter predicts chunks and exposes optional spatial attention and real CPU stage timings. Templates accept injected external inference functions and document explicit normalization/frame/unit conversion requirements.

Simulator provides calibrated orthographic RGB, seeded noise, gripper attachment and object following, snapshot/restore, per-command timeout budget, and deterministic injected partial-execution failures. Real actuator protocol requires execute/readback/restore/emergency_stop; hardware restore means a validated compensating command, not setting software coordinates. Timeout retry is allowed only after confirmed restore. Recovery failure triggers emergency stop. Terminal failures and successful runs serialize trace metadata and events.

## Safety and limitations
Fail closed for stale observations, PLC estop/not ready, missing target, low confidence, invalid model outputs, unsafe path and uncertain recovery. Collision checks include the entire segment and configured tool radius. Model confidence is trained synthetic task validity, not epistemic uncertainty or a production-calibrated probability. Simulator has no dynamics, torque limits, self-collision or certified protective stops. CPU latency figures are measured warm timings and include hardware details; no universal latency promise.

## Verification
Tests exercise dimensions, batching, determinism, checkpoint use, conditioning, invalid schema inputs, swept collision, clipping, angular limits, confidence and grounding gates, convergence across seeds, partial execution rollback, retry exhaustion, recovery failure and traces. Run pytest -v, figure generator, CLI demo/safety/profile in that order for final acceptance. Capture actual metrics JSON and embed those values in both READMEs.
