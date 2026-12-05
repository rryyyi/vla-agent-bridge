import json

import numpy as np
import pytest


def test_simulator_partial_timeout_is_reversible():
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv(timeout_calls={1})
    snapshot = env.snapshot()
    with pytest.raises(TimeoutError):
        env.execute(np.array([0.02, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0]), timeout_s=0.1)
    assert not np.array_equal(env.position, snapshot.position)
    env.restore(snapshot)
    assert np.array_equal(env.position, snapshot.position)


@pytest.mark.parametrize("seed", [3, 7, 19])
def test_closed_loop_pick_place_converges(seed):
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv(seed=seed, noise_std=0.0002)
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert result.success, result.reason
    assert np.linalg.norm(env.object_position - env.goal) < 0.035
    assert not env.attached and len(result.trace) > 10
    assert result.trace[-1]["state"] == "succeeded"


def test_timeout_retry_and_trace_export(tmp_path):
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv(timeout_calls={2})
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert result.success, result.reason
    assert any(row["event"] == "rollback" for row in result.trace)
    result.save(tmp_path / "trace.json")
    assert json.loads((tmp_path / "trace.json").read_text())["success"]


def test_exhausted_retries_halt_with_restored_state():
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv(timeout_calls=set(range(1, 100)))
    before = env.position.copy()
    result = ClosedLoopVLAController(MiniVLAAdapter(), env, max_retries=1).run()
    assert not result.success and env.stopped
    assert np.array_equal(before, env.position)
    assert env.command_count == 2


def test_failed_rollback_emergency_stops_without_retry():
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv(timeout_calls={1}, restore_fails=True)
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert not result.success and env.stopped
    assert env.command_count == 1
    assert "recovery_failed" in result.reason


def test_unexpected_actuator_error_rolls_back_and_halts():
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    class BrokenActuator(TabletopEnv):
        def execute(self, action, timeout_s):
            self.position += action[:3] * 0.5
            raise OSError("link disconnected after partial motion")

    env = BrokenActuator()
    before = env.position.copy()
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert not result.success and env.stopped
    assert np.array_equal(before, env.position)
    assert any(row["event"] == "rollback" for row in result.trace)


def test_acknowledged_but_unsafe_readback_rolls_back():
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    class RunawayActuator(TabletopEnv):
        def execute(self, action, timeout_s):
            self.position[:] = [0.5, 0.5, 0.15]

    env = RunawayActuator()
    before = env.position.copy()
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert not result.success and env.stopped
    assert np.array_equal(before, env.position)
    assert any(row["event"] == "rollback" for row in result.trace)


def test_failed_recovery_readback_is_not_retried():
    from vla_bridge.controller import ClosedLoopVLAController
    from vla_bridge.mini_vla import MiniVLAAdapter
    from vla_bridge.sim_env import TabletopEnv

    class FalseRecovery(TabletopEnv):
        def restore(self, snapshot):
            pass

    env = FalseRecovery(timeout_calls={1})
    result = ClosedLoopVLAController(MiniVLAAdapter(), env).run()
    assert not result.success and env.stopped
    assert env.command_count == 1 and result.reason == "recovery_failed"


def test_simulator_rejects_execution_after_stop():
    from vla_bridge.sim_env import TabletopEnv

    env = TabletopEnv()
    env.emergency_stop()
    with pytest.raises(RuntimeError):
        env.execute(np.zeros(7), timeout_s=0.1)
