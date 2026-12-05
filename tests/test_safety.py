import time

import numpy as np
import pytest
import torch


def test_translation_rotation_and_workspace_limits():
    from vla_bridge.safety import ActionSafetyFilter

    guard = ActionSafetyFilter(obstacles=[])
    result = guard.filter(np.array([0.98, 0.5, 0.4]), np.array([2.0, 1.0, 0.0, 4.0, 0.0, 0.0, 2.0]))
    assert np.linalg.norm(result.action[:3]) <= 0.040001
    assert np.linalg.norm(result.action[3:6]) <= 0.080001
    assert np.all(np.array([0.98, 0.5, 0.4]) + result.action[:3] <= guard.upper)
    assert result.action[6] == 1.0 and result.modified


def test_swept_collision_not_just_endpoint():
    from vla_bridge.safety import AABB, ActionSafetyFilter

    obstacle = AABB((0.49, 0.3, 0.0), (0.51, 0.7, 0.5))
    guard = ActionSafetyFilter(obstacles=[obstacle], max_translation=0.5)
    result = guard.filter(np.array([0.3, 0.5, 0.3]), np.array([0.4, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]))
    assert result.blocked and "collision" in result.reasons
    assert np.all(result.action == 0)


def test_nonfinite_and_invalid_dt_fail_closed():
    from vla_bridge.safety import ActionSafetyFilter

    guard = ActionSafetyFilter()
    for dt, value in [(0.0, 0.0), (0.1, np.nan), (0.1, np.inf)]:
        with pytest.raises(ValueError):
            guard.filter(np.zeros(3), np.full(7, value), dt=dt)


def test_confidence_missing_target_and_stale_are_blocked():
    from vla_bridge.grounding import ConfidenceGuardrail
    from vla_bridge.schemas import ActionChunk, MultiModalObservation

    guard = ConfidenceGuardrail()
    image = torch.zeros(3, 64, 64)
    image[0, 24:32, 24:32] = 1.0
    obs = MultiModalObservation(
        rgb=image,
        joints=torch.zeros(1, 7),
        plc=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        instruction="pick red object",
    )
    low = ActionChunk(actions=torch.zeros(1, 7), confidence=torch.tensor([0.1]))
    high = ActionChunk(actions=torch.zeros(1, 7), confidence=torch.tensor([0.99]))
    assert not guard.check(obs, low).allowed
    assert guard.check(obs, high).allowed
    assert not guard.check(obs.model_copy(update={"rgb": torch.zeros_like(image)}), high).allowed
    assert not guard.check(
        obs.model_copy(update={"timestamp": time.monotonic() - 10}), high
    ).allowed
    assert not guard.check(
        obs.model_copy(update={"plc": torch.tensor([[1.0, 1.0, 0.0, 0.0]])}), high
    ).allowed


def test_attention_disagreement_blocks_hallucination():
    from vla_bridge.grounding import ConfidenceGuardrail
    from vla_bridge.schemas import ActionChunk, MultiModalObservation

    image = torch.zeros(3, 64, 64)
    image[0, 24:32, 24:32] = 1.0
    obs = MultiModalObservation(
        rgb=image,
        joints=torch.zeros(1, 7),
        plc=torch.tensor([[1.0, 0.0, 0.0, 0.0]]),
        instruction="pick red object",
    )
    chunk = ActionChunk(actions=torch.zeros(1, 7), confidence=torch.ones(1))
    attention = torch.zeros(8, 8)
    attention[7, 7] = 1.0
    assert not ConfidenceGuardrail().check(obs, chunk, attention).allowed
