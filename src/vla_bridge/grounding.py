"""Independent synthetic target localization and fail-closed semantic gates."""

from __future__ import annotations

import time
from dataclasses import dataclass

import numpy as np
import torch
from torch.nn import functional as F

from vla_bridge.schemas import ActionChunk, MultiModalObservation


@dataclass(frozen=True)
class GroundingResult:
    allowed: bool
    reason: str
    bbox: tuple[int, int, int, int] | None = None
    keypoint: tuple[float, float] | None = None
    attention_mass: float | None = None


def locate_red(rgb: torch.Tensor) -> tuple[tuple[int, int, int, int], tuple[float, float]] | None:
    """Calibrated simulator detector; replace with a real detector for real sensors."""
    mask = (rgb[0] > 0.6) & (rgb[0] > rgb[1] * 1.8) & (rgb[0] > rgb[2] * 1.8)
    y, x = torch.where(mask)
    if len(x) < 4:
        return None
    return (int(x.min()), int(y.min()), int(x.max()) + 1, int(y.max()) + 1), (
        float(x.float().mean()),
        float(y.float().mean()),
    )


class ConfidenceGuardrail:
    def __init__(
        self, threshold: float = 0.65, max_age_s: float = 2.0, min_attention_mass: float = 0.035
    ) -> None:
        if not 0 <= threshold <= 1 or max_age_s <= 0 or not 0 <= min_attention_mass <= 1:
            raise ValueError("invalid confidence gate configuration")
        self.threshold, self.max_age_s = threshold, max_age_s
        self.min_attention_mass = min_attention_mass

    def check(
        self,
        observation: MultiModalObservation,
        chunk: ActionChunk,
        attention: torch.Tensor | None = None,
    ) -> GroundingResult:
        age = time.monotonic() - observation.timestamp
        if not np.isfinite(age) or age < -0.01 or age > self.max_age_s:
            return GroundingResult(False, "stale_observation")
        if observation.plc[-1, 0] < 0.5 or observation.plc[-1, 1] > 0.5:
            return GroundingResult(False, "plc_interlock")
        if not torch.isfinite(chunk.actions).all() or not torch.isfinite(chunk.confidence).all():
            return GroundingResult(False, "invalid_action")
        if float(chunk.confidence.min()) < self.threshold:
            return GroundingResult(False, "low_confidence")
        detection = locate_red(observation.rgb)
        if detection is None:
            return GroundingResult(False, "target_missing")
        bbox, keypoint = detection
        mass: float | None = None
        if attention is not None:
            if (
                attention.ndim != 2
                or not torch.isfinite(attention).all()
                or (attention < 0).any()
                or attention.sum() <= 0
            ):
                return GroundingResult(False, "invalid_attention", bbox, keypoint)
            height, width = observation.rgb.shape[1:]
            heat = F.interpolate(
                attention[None, None], (height, width), mode="bilinear", align_corners=False
            )[0, 0]
            heat /= heat.sum()
            x0, y0, x1, y1 = bbox
            mass = float(
                heat[
                    max(0, y0 - 4) : min(height, y1 + 4), max(0, x0 - 4) : min(width, x1 + 4)
                ].sum()
            )
            if mass < self.min_attention_mass:
                return GroundingResult(False, "attention_disagreement", bbox, keypoint, mass)
        return GroundingResult(True, "verified", bbox, keypoint, mass)
