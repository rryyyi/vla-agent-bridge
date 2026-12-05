"""Tiny genuinely trainable VLA with inspectable spatial cross-attention."""

from __future__ import annotations

import time
from pathlib import Path

import torch
from torch import nn
from torch.nn import functional as F

from vla_bridge.adapters import BaseVLAAdapter
from vla_bridge.schemas import ActionChunk, MultiModalObservation

VOCAB = ["<pad>", "<unk>", "pick", "place", "lift", "transfer", "release", "red", "object"]
CHECKPOINT = Path(__file__).parent / "checkpoints" / "mini_vla.pt"


def tokenize(instructions: list[str], length: int = 6) -> torch.Tensor:
    lookup = {word: index for index, word in enumerate(VOCAB)}
    return torch.tensor(
        [
            [lookup.get(w, 1) for w in text.lower().split()[:length]]
            + [0] * max(0, length - len(text.split()))
            for text in instructions
        ]
    )


class MiniVLAModel(nn.Module):
    """CNN + text query cross-attention + state-conditioned continuous action heads.

    State [x,y,z,roll,pitch,yaw,gripper] uses metres/radians. RGB is an
    orthographic simulator image. Learned position tokens preserve image geometry.
    """

    def __init__(self, seed: int = 7) -> None:
        super().__init__()
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            self.visual = nn.Sequential(
                nn.Conv2d(3, 16, 5, stride=2, padding=2),
                nn.GELU(),
                nn.Conv2d(16, 32, 3, stride=2, padding=1),
                nn.GELU(),
                nn.Conv2d(32, 32, 3, stride=2, padding=1),
                nn.GELU(),
            )
            self.embedding = nn.Embedding(len(VOCAB), 32, padding_idx=0)
            self.position = nn.Parameter(torch.randn(1, 64, 32) * 0.02)
            self.cross_attention = nn.MultiheadAttention(32, 2, batch_first=True)
            self.action_head = nn.Sequential(nn.Linear(71, 64), nn.GELU(), nn.Linear(64, 7))
            self.confidence_head = nn.Sequential(nn.Linear(64, 32), nn.GELU(), nn.Linear(32, 1))
        self.timings_ms: dict[str, float] = {}

    def forward(
        self, images: torch.Tensor, tokens: torch.Tensor, states: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        start = time.perf_counter_ns()
        images = F.interpolate(images, size=(64, 64), mode="bilinear", align_corners=False)
        spatial = self.visual(images).flatten(2).transpose(1, 2) + self.position
        encoded = time.perf_counter_ns()
        mask = (tokens != 0).unsqueeze(-1)
        text = (self.embedding(tokens) * mask).sum(1) / mask.sum(1).clamp_min(1)
        fused, weights = self.cross_attention(text[:, None], spatial, spatial)
        features = torch.cat((fused[:, 0], text), dim=-1)
        fusion = time.perf_counter_ns()
        raw = self.action_head(torch.cat((features, states), dim=-1))
        actions = torch.cat(
            (
                torch.tanh(raw[:, :3]) * 0.06,
                torch.tanh(raw[:, 3:6]) * 0.1,
                torch.sigmoid(raw[:, 6:]),
            ),
            dim=-1,
        )
        confidence = torch.sigmoid(self.confidence_head(features)).squeeze(-1)
        end = time.perf_counter_ns()
        self.timings_ms = {
            "visual_encode": (encoded - start) / 1e6,
            "fusion": (fusion - encoded) / 1e6,
            "action_decode": (end - fusion) / 1e6,
        }
        return actions, confidence, weights[:, 0].reshape(-1, 8, 8)


class MiniVLAAdapter(BaseVLAAdapter):
    def __init__(self, pretrained: bool = True, seed: int = 7) -> None:
        self.model = MiniVLAModel(seed).eval()
        if pretrained:
            if not CHECKPOINT.exists():
                raise FileNotFoundError("Run python scripts/train_mini.py to create the checkpoint")
            self.model.load_state_dict(
                torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
            )
        self.attention: torch.Tensor | None = None
        self.timings_ms: dict[str, float] = {}

    @torch.inference_mode()
    def predict(self, observation: MultiModalObservation) -> ActionChunk:
        actions, confidence, attention = self.model(
            observation.rgb[None], tokenize([observation.instruction]), observation.joints[-1:]
        )
        self.attention = attention[0].clone()
        self.timings_ms = self.model.timings_ms.copy()
        return ActionChunk(actions=actions, confidence=confidence)
