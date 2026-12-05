"""Cartesian geometric safety. Not a robot-specific dynamics or IK validator."""

from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from numpy.typing import NDArray

Vector = NDArray[np.float64]


@dataclass(frozen=True)
class AABB:
    lower: tuple[float, float, float]
    upper: tuple[float, float, float]

    def __post_init__(self) -> None:
        if not np.isfinite([self.lower, self.upper]).all() or np.any(
            np.array(self.lower) >= np.array(self.upper)
        ):
            raise ValueError("AABB requires finite ordered corners")

    def intersects(self, start: Vector, end: Vector, margin: float = 0.0) -> bool:
        """Slab intersection catches tunnelling and points inside the expanded box."""
        lower, upper = np.array(self.lower) - margin, np.array(self.upper) + margin
        t_min, t_max = 0.0, 1.0
        for axis in range(3):
            delta = end[axis] - start[axis]
            if abs(delta) < 1e-12:
                if start[axis] < lower[axis] or start[axis] > upper[axis]:
                    return False
            else:
                near, far = sorted(
                    ((lower[axis] - start[axis]) / delta, (upper[axis] - start[axis]) / delta)
                )
                t_min, t_max = max(t_min, near), min(t_max, far)
                if t_min > t_max:
                    return False
        return True


@dataclass
class SafetyResult:
    action: Vector
    modified: bool
    blocked: bool
    reasons: list[str] = field(default_factory=list)


class ActionSafetyFilter:
    def __init__(
        self,
        obstacles: list[AABB] | None = None,
        max_translation: float = 0.04,
        max_angular_speed: float = 0.8,
        tool_radius: float = 0.012,
    ) -> None:
        self.lower = np.array([0.0, 0.0, 0.025])
        self.upper = np.array([1.0, 1.0, 0.65])
        self.obstacles = (
            obstacles if obstacles is not None else [AABB((0.43, 0.25, 0.0), (0.57, 0.72, 0.29))]
        )
        if not np.isfinite([max_translation, max_angular_speed, tool_radius]).all() or (
            max_translation <= 0 or max_angular_speed <= 0 or tool_radius < 0
        ):
            raise ValueError("invalid safety configuration")
        self.max_translation = max_translation
        self.max_angular_speed = max_angular_speed
        self.tool_radius = tool_radius

    def filter(self, position: Vector, action: Vector, dt: float = 0.1) -> SafetyResult:
        position, action = np.asarray(position, dtype=float), np.asarray(action, dtype=float)
        if (
            position.shape != (3,)
            or action.shape != (7,)
            or not np.isfinite(np.concatenate((position, action, [dt]))).all()
            or dt <= 0
        ):
            raise ValueError("finite position[3], action[7] and positive dt required")
        if np.any(position < self.lower) or np.any(position > self.upper):
            return SafetyResult(np.zeros(7), True, True, ["invalid_start"])
        safe = action.copy()
        reasons: list[str] = []
        for section, limit, label in [
            (slice(0, 3), self.max_translation, "translation_limit"),
            (slice(3, 6), self.max_angular_speed * dt, "angular_limit"),
        ]:
            norm = np.linalg.norm(safe[section])
            if norm > limit:
                safe[section] *= limit / norm
                reasons.append(label)
        end = np.clip(position + safe[:3], self.lower, self.upper)
        if not np.allclose(end, position + safe[:3]):
            reasons.append("workspace")
        safe[:3] = end - position
        safe[6] = np.clip(safe[6], 0.0, 1.0)
        if any(box.intersects(position, end, self.tool_radius) for box in self.obstacles):
            return SafetyResult(np.zeros(7), True, True, reasons + ["collision"])
        return SafetyResult(safe, not np.allclose(action, safe), False, reasons)
