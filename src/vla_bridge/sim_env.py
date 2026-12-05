"""Seeded kinematic tabletop with orthographic RGB and reversible actuator faults."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Protocol

import numpy as np
import torch

from vla_bridge.safety import Vector
from vla_bridge.schemas import MultiModalObservation


@dataclass
class Snapshot:
    position: Vector
    orientation: Vector
    object_position: Vector
    gripper: float
    attached: bool
    rng_state: Mapping[str, Any]


class Actuator(Protocol):
    position: Vector
    object_position: Vector
    goal: Vector
    attached: bool
    stopped: bool

    def observe(self, instruction: str) -> MultiModalObservation: ...
    def execute(self, action: Vector, timeout_s: float) -> None: ...
    def snapshot(self) -> Snapshot: ...
    def restore(self, snapshot: Snapshot) -> None: ...
    def emergency_stop(self) -> None: ...


def render_scene(target: Vector, position: Vector, goal: Vector, size: int = 64) -> torch.Tensor:
    """Orthographic XY camera, x right, y up; red object, cyan tool, green goal."""
    y, x = np.mgrid[0:size, 0:size]
    image = np.empty((3, size, size), dtype=np.float32)
    image[:] = np.array([0.055, 0.075, 0.12])[:, None, None]
    image[:, ::8, :] += 0.025
    image[:, :, ::8] += 0.025
    obstacle = (x / size > 0.43) & (x / size < 0.57) & (1 - y / size > 0.25) & (1 - y / size < 0.72)
    image[:, obstacle] = np.array([0.22, 0.11, 0.16])[:, None]
    for point, color, radius in [
        (goal, [0.1, 0.75, 0.4], 4.0),
        (position, [0.1, 0.7, 0.9], 2.0),
        (target, [0.98, 0.16, 0.1], 3.5),
    ]:
        cx, cy = point[0] * (size - 1), (1 - point[1]) * (size - 1)
        mask = (x - cx) ** 2 + (y - cy) ** 2 <= radius**2
        image[:, mask] = np.array(color)[:, None]
    return torch.from_numpy(image)


class TabletopEnv:
    """No rigid-body dynamics. Timeout injection happens after partial physical motion."""

    def __init__(
        self,
        seed: int = 7,
        noise_std: float = 0.0,
        timeout_calls: set[int] | None = None,
        restore_fails: bool = False,
    ) -> None:
        if not np.isfinite(noise_std) or not 0 <= noise_std <= 0.001:
            raise ValueError("supported simulator noise_std is 0..0.001 m")
        self.rng = np.random.default_rng(seed)
        self.position = np.array([0.17, 0.22, 0.36])
        self.orientation = np.zeros(3)
        self.object_position = np.array([0.28, 0.57, 0.045])
        self.goal = np.array([0.78, 0.62, 0.045])
        self.gripper, self.attached, self.stopped = 0.0, False, False
        self.noise_std, self.timeout_calls = noise_std, timeout_calls or set()
        self.restore_fails, self.command_count = restore_fails, 0
        self.history: list[torch.Tensor] = []

    def observe(self, instruction: str) -> MultiModalObservation:
        state = torch.tensor(
            np.r_[self.position, self.orientation, self.gripper], dtype=torch.float32
        )
        self.history.append(state)
        self.history = self.history[-4:]
        plc = torch.tensor(
            [[float(not self.stopped), float(self.stopped), float(self.attached), 0.0]]
            * len(self.history)
        )
        return MultiModalObservation(
            rgb=render_scene(self.object_position, self.position, self.goal),
            joints=torch.stack(self.history),
            plc=plc,
            instruction=instruction,
        )

    def snapshot(self) -> Snapshot:
        import copy

        return Snapshot(
            self.position.copy(),
            self.orientation.copy(),
            self.object_position.copy(),
            self.gripper,
            self.attached,
            copy.deepcopy(self.rng.bit_generator.state),
        )

    def restore(self, snapshot: Snapshot) -> None:
        import copy

        if self.restore_fails:
            raise RuntimeError("actuator recovery acknowledgement missing")
        self.position, self.orientation = snapshot.position.copy(), snapshot.orientation.copy()
        self.object_position = snapshot.object_position.copy()
        self.gripper, self.attached = snapshot.gripper, snapshot.attached
        self.rng.bit_generator.state = copy.deepcopy(snapshot.rng_state)

    def _apply(self, action: Vector, scale: float = 1.0) -> None:
        self.position += action[:3] * scale + self.rng.normal(0.0, self.noise_std, 3)
        self.orientation += action[3:6] * scale
        self.gripper = float(action[6])
        if self.gripper > 0.65 and np.linalg.norm(self.position - self.object_position) < 0.035:
            self.attached = True
        if self.gripper < 0.35:
            self.attached = False
        if self.attached:
            self.object_position = self.position.copy()

    def execute(self, action: Vector, timeout_s: float = 0.1) -> None:
        if self.stopped:
            raise RuntimeError("actuator stopped")
        if action.shape != (7,) or not np.isfinite(action).all() or timeout_s <= 0:
            raise ValueError("invalid actuator command")
        self.command_count += 1
        if self.command_count in self.timeout_calls or timeout_s < 0.001:
            self._apply(action, 0.5)
            raise TimeoutError("simulated acknowledgement timeout after partial motion")
        self._apply(action)

    def emergency_stop(self) -> None:
        self.stopped = True
