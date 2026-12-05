"""Validated bridge boundary. SI units; RGB is CHW float32 on CPU."""

from __future__ import annotations

import time
from typing import Self

import torch
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator


class TensorSchema(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True, frozen=True)

    @field_validator("*", mode="before")
    @classmethod
    def finite_tensor(cls, value: object) -> object:
        if isinstance(value, torch.Tensor):
            if value.device.type != "cpu" or not torch.isfinite(value).all():
                raise ValueError("boundary tensors must be finite and on CPU")
            return value.detach().to(torch.float32).clone()
        return value


class MultiModalObservation(TensorSchema):
    rgb: torch.Tensor
    joints: torch.Tensor
    plc: torch.Tensor
    instruction: str = Field(min_length=1)
    timestamp: float = Field(default_factory=time.monotonic, allow_inf_nan=False)

    @model_validator(mode="after")
    def dimensions(self) -> Self:
        if self.rgb.ndim != 3 or self.rgb.shape[0] != 3 or min(self.rgb.shape[1:]) < 8:
            raise ValueError("RGB must have shape [3,H,W], H,W >= 8")
        if not ((self.rgb >= 0) & (self.rgb <= 1)).all():
            raise ValueError("RGB values must be in [0,1]")
        if self.joints.ndim != 2 or self.joints.shape[1] != 7 or len(self.joints) < 1:
            raise ValueError("joint history must be [T,7]")
        if self.plc.shape != (len(self.joints), 4):
            raise ValueError("PLC history must be [T,4], aligned with joints")
        if not self.instruction.strip():
            raise ValueError("instruction cannot be blank")
        return self


class ActionChunk(TensorSchema):
    """[K,7]: Cartesian deltas (m, rad), then absolute gripper [0,1]."""

    actions: torch.Tensor
    confidence: torch.Tensor

    @model_validator(mode="after")
    def dimensions(self) -> Self:
        if self.actions.ndim != 2 or self.actions.shape[1] != 7 or len(self.actions) < 1:
            raise ValueError("actions must be [K,7], K >= 1")
        if self.confidence.shape != (len(self.actions),):
            raise ValueError("confidence must be [K]")
        if not ((self.confidence >= 0) & (self.confidence <= 1)).all():
            raise ValueError("confidence must be in [0,1]")
        return self
