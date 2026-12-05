"""External model boundaries; implementations must output SI-unit base-frame deltas."""

from __future__ import annotations

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch

from vla_bridge.schemas import ActionChunk, MultiModalObservation


class BaseVLAAdapter(ABC):
    """GPU backends must synchronize before reporting wall-clock stage timings."""

    attention: torch.Tensor | None = None

    @abstractmethod
    def predict(self, observation: MultiModalObservation) -> ActionChunk:
        """Return validated, denormalized actions in the robot base frame."""
        raise NotImplementedError


class OpenVLAAdapter(BaseVLAAdapter):
    """Inject processor + predict_action backend; denormalize with dataset statistics.

    Backend owns checkpoint loading, device selection, camera preprocessing,
    rotation convention and gripper conversion. No network access in this template.
    """

    def __init__(self, backend: Callable[[MultiModalObservation], ActionChunk]) -> None:
        self.backend = backend

    def predict(self, observation: MultiModalObservation) -> ActionChunk:
        return self.backend(observation)


class QwenVLAdapter(OpenVLAAdapter):
    """Inject a Qwen-VL backend with a separately trained action head/strict decoder.

    A generic text response is not executable motion: parse, validate and convert
    it into ActionChunk explicitly in the injected backend.
    """
