"""Receding-horizon execution: one validated action, readback, then replan."""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from enum import StrEnum
from pathlib import Path
from typing import Any

import numpy as np

from vla_bridge.adapters import BaseVLAAdapter
from vla_bridge.grounding import ConfidenceGuardrail
from vla_bridge.safety import ActionSafetyFilter, Vector
from vla_bridge.sim_env import Actuator


class ControlState(StrEnum):
    PICK = "pick"
    GRASP = "grasp"
    LIFT = "lift"
    TRANSFER = "transfer"
    PLACE = "place"
    RELEASE = "release"
    SUCCEEDED = "succeeded"
    HALTED = "halted"


@dataclass
class RunResult:
    success: bool
    reason: str
    trace: list[dict[str, Any]]
    elapsed_ms: float

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(
            json.dumps(
                {
                    "success": self.success,
                    "reason": self.reason,
                    "elapsed_ms": self.elapsed_ms,
                    "trace": self.trace,
                },
                indent=2,
                allow_nan=False,
            )
            + "\n",
            encoding="utf-8",
        )


class ClosedLoopVLAController:
    def __init__(
        self,
        adapter: BaseVLAAdapter,
        actuator: Actuator,
        safety: ActionSafetyFilter | None = None,
        grounding: ConfidenceGuardrail | None = None,
        max_retries: int = 2,
        timeout_s: float = 0.1,
    ) -> None:
        if max_retries < 0 or not np.isfinite(timeout_s) or timeout_s <= 0:
            raise ValueError("invalid execution budget")
        self.adapter, self.env = adapter, actuator
        self.safety, self.grounding = (
            safety or ActionSafetyFilter(),
            grounding or ConfidenceGuardrail(),
        )
        self.max_retries, self.timeout_s = max_retries, timeout_s
        self.state = ControlState.PICK
        self.trace: list[dict[str, Any]] = []

    def _target(self) -> Vector:
        if self.state in (ControlState.PICK, ControlState.GRASP):
            return self.env.object_position.copy()
        if self.state == ControlState.LIFT:
            return np.r_[self.env.position[:2], 0.42]
        if self.state == ControlState.TRANSFER:
            return np.r_[self.env.goal[:2], 0.42]
        return self.env.goal.copy()

    def _advance(self) -> None:
        distance = np.linalg.norm(self.env.position - self._target())
        if self.state == ControlState.PICK and distance < 0.030:
            self.state = ControlState.GRASP
        elif self.state == ControlState.GRASP and self.env.attached:
            self.state = ControlState.LIFT
        elif self.state == ControlState.LIFT and self.env.position[2] > 0.40:
            self.state = ControlState.TRANSFER
        elif self.state == ControlState.TRANSFER and distance < 0.024:
            self.state = ControlState.PLACE
        elif self.state == ControlState.PLACE and distance < 0.023:
            self.state = ControlState.RELEASE
        elif self.state == ControlState.RELEASE and not self.env.attached:
            if np.linalg.norm(self.env.object_position - self.env.goal) < 0.035:
                self.state = ControlState.SUCCEEDED

    def _event(self, event: str, **fields: Any) -> None:
        self.trace.append(
            {
                "index": len(self.trace),
                "event": event,
                "state": self.state.value,
                "position": self.env.position.tolist(),
                **fields,
            }
        )

    def _execute(self, action: Vector) -> bool:
        snapshot = self.env.snapshot()
        for attempt in range(self.max_retries + 1):
            try:
                self.env.execute(action, timeout_s=self.timeout_s)
                readback = self.env.snapshot()
                actual = np.r_[
                    readback.position - snapshot.position,
                    readback.orientation - snapshot.orientation,
                    readback.gripper,
                ]
                verified = self.safety.filter(snapshot.position, actual)
                if (
                    verified.blocked
                    or np.linalg.norm(actual[:3] - action[:3]) > 0.006
                    or np.linalg.norm(actual[3:6] - action[3:6]) > 0.01
                ):
                    raise RuntimeError("execution readback outside safe tracking tolerance")
                return True
            except Exception as error:
                self._event("execution_failure", attempt=attempt, error=type(error).__name__)
                try:
                    self.env.restore(snapshot)
                    restored = self.env.snapshot()
                    if not (
                        np.allclose(restored.position, snapshot.position, atol=1e-8, rtol=0)
                        and np.allclose(
                            restored.orientation, snapshot.orientation, atol=1e-8, rtol=0
                        )
                        and np.allclose(
                            restored.object_position, snapshot.object_position, atol=1e-8, rtol=0
                        )
                        and restored.gripper == snapshot.gripper
                        and restored.attached == snapshot.attached
                    ):
                        raise RuntimeError("recovery readback mismatch")
                    self._event("rollback", attempt=attempt)
                    if not isinstance(error, TimeoutError):
                        return False
                except Exception:
                    self._event("recovery_failed")
                    return False
        return False

    def run(self, max_steps: int = 220) -> RunResult:
        start = time.perf_counter()
        reason = "step_budget_exhausted"
        for step in range(max_steps):
            try:
                self._advance()
                if self.state == ControlState.SUCCEEDED:
                    self._event("complete", step=step)
                    return RunResult(
                        True, "object_placed", self.trace, (time.perf_counter() - start) * 1000
                    )
                instruction_phase = "lift" if self.state == ControlState.GRASP else self.state.value
                observation = self.env.observe(f"{instruction_phase} red object")
                loop_start = time.perf_counter_ns()
                chunk = self.adapter.predict(observation)
                safety_start = time.perf_counter_ns()
                grounding = self.grounding.check(observation, chunk, self.adapter.attention)
                if not grounding.allowed:
                    reason = grounding.reason
                    self._event("guardrail_block", reason=reason)
                    break
                raw = chunk.actions[0].numpy().astype(float)
                # Phase interlock: hold during grasp/release; learned Cartesian policy otherwise.
                if self.state in (ControlState.GRASP, ControlState.RELEASE):
                    raw[:6] = 0.0
                raw[6] = float(
                    self.state
                    in (
                        ControlState.GRASP,
                        ControlState.LIFT,
                        ControlState.TRANSFER,
                        ControlState.PLACE,
                    )
                )
                checked = self.safety.filter(self.env.position, raw)
                safety_ms = (time.perf_counter_ns() - safety_start) / 1e6
                if checked.blocked:
                    reason = "kinematic_guardrail"
                    self._event("guardrail_block", reasons=checked.reasons)
                    break
                distance = float(np.linalg.norm(self.env.position - self.env.goal))
                if not self._execute(checked.action):
                    reason = (
                        "recovery_failed"
                        if self.trace[-1]["event"] == "recovery_failed"
                        else "retry_budget_exhausted"
                    )
                    break
                self._event(
                    "step",
                    step=step,
                    raw_action=raw.tolist(),
                    action=checked.action.tolist(),
                    confidence=float(chunk.confidence[0]),
                    distance=distance,
                    object_position=self.env.object_position.tolist(),
                    modified=checked.modified,
                    reasons=checked.reasons,
                    attention_mass=grounding.attention_mass,
                    timings_ms={
                        **getattr(self.adapter, "timings_ms", {}),
                        "safety_check": safety_ms,
                        "end_to_end": (time.perf_counter_ns() - loop_start) / 1e6,
                    },
                )
            except Exception as error:
                reason = f"exception:{type(error).__name__}"
                self._event("exception", error=str(error))
                break
        self.env.emergency_stop()
        self.state = ControlState.HALTED
        self._event("halt", reason=reason)
        return RunResult(False, reason, self.trace, (time.perf_counter() - start) * 1000)
