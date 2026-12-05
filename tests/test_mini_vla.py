import numpy as np
import pytest
import torch
from pydantic import ValidationError


def observation():
    from vla_bridge.schemas import MultiModalObservation

    return MultiModalObservation(
        rgb=torch.zeros(3, 64, 64),
        joints=torch.zeros(2, 7),
        plc=torch.ones(2, 4),
        instruction="pick red object",
    )


def test_schema_rejects_nonfinite_and_wrong_shapes():
    from vla_bridge.schemas import ActionChunk

    for bad in [torch.full((1, 7), float("nan")), torch.zeros(1, 6)]:
        with pytest.raises(ValidationError):
            ActionChunk(actions=bad, confidence=torch.ones(1))
    with pytest.raises(ValidationError):
        observation().model_copy(update={}).__class__(
            rgb=torch.zeros(3, 64, 64),
            joints=torch.zeros(2, 7),
            plc=torch.ones(3, 4),
            instruction="pick",
        )


def test_real_forward_batch_attention_and_determinism():
    from vla_bridge.mini_vla import MiniVLAModel, tokenize

    model = MiniVLAModel(seed=7).eval()
    image = torch.rand(3, 3, 64, 64)
    tokens = tokenize(["pick red object", "place red object", "lift red object"])
    state = torch.rand(3, 7)
    with torch.inference_mode():
        a, c, attention = model(image, tokens, state)
        again = model(image, tokens, state)
    assert a.shape == (3, 7) and c.shape == (3,) and attention.shape == (3, 8, 8)
    assert torch.equal(a, again[0])
    assert torch.allclose(attention.sum((1, 2)), torch.ones(3), atol=1e-5)
    assert torch.isfinite(a).all() and ((c >= 0) & (c <= 1)).all()
    changed_image = model(torch.zeros_like(image), tokens, state)[0]
    changed_text = model(image, tokenize(["release blue object"] * 3), state)[0]
    assert not torch.allclose(a, changed_image)
    assert not torch.allclose(a, changed_text)


def test_seed_does_not_mutate_global_rng():
    from vla_bridge.mini_vla import MiniVLAModel

    torch.manual_seed(42)
    before = torch.random.get_rng_state().clone()
    MiniVLAModel(seed=9)
    assert torch.equal(before, torch.random.get_rng_state())


def test_adapter_returns_valid_action_and_profile():
    from vla_bridge.mini_vla import MiniVLAAdapter

    adapter = MiniVLAAdapter(pretrained=False)
    chunk = adapter.predict(observation())
    assert chunk.actions.shape == (1, 7)
    assert set(adapter.timings_ms) == {"visual_encode", "fusion", "action_decode"}
    assert all(np.isfinite(v) and v >= 0 for v in adapter.timings_ms.values())


def test_external_templates_call_injected_backend():
    from vla_bridge.adapters import OpenVLAAdapter, QwenVLAdapter
    from vla_bridge.schemas import ActionChunk

    def backend(obs):
        return ActionChunk(actions=torch.zeros(1, 7), confidence=torch.tensor([0.9]))

    for cls in (OpenVLAAdapter, QwenVLAdapter):
        assert cls(backend).predict(observation()).actions.shape == (1, 7)
