"""The three-layer driving stack: same actions as the old system, layers kept separate."""

import numpy as np
from driving.safemetadrive.unified import UnifiedDrivingSystem
from driving.stack.system import DrivingStack, StackConfig
from tests.test_vlm_lanes import _blocked_obs


def _lockstep(params, steps=40, answer=None):
    obs = _blocked_obs()
    old = UnifiedDrivingSystem(obs, **params)
    new = DrivingStack(obs, StackConfig.from_legacy(**dict(params)))
    for _ in range(steps):
        if answer is not None and old._core.awaiting_decision:
            old._core.deliver_decision(answer)
            new.deliver_decision(answer)
        assert old.act() == new.act()
    return old, new


def test_same_actions_as_old_system():
    for params in (dict(tracker="analytic"), dict(tracker="analytic", use_safety_filter=False),
                   dict(tracker="analytic", decision_delay_steps=20),
                   dict(tracker="analytic", router="none", option_reserve_m=0.0)):
        old, new = _lockstep(params)
        assert (old.changes, old.interventions, old.reserve_active_steps) == \
               (new.changes, new.interventions, new.reserve_active_steps)


def test_outside_chooser_question_and_answer():
    old, new = _lockstep(dict(tracker="analytic", router="external"), answer=1)
    assert old.changes == new.changes


def test_legacy_options_outside_the_stack_are_rejected():
    import pytest
    with pytest.raises(ValueError):
        StackConfig.from_legacy(router="always_poll")
    with pytest.raises(ValueError):
        StackConfig.from_legacy(use_viability_reserve=True)


def test_filter_disabled_leaves_bend_speed_only():
    obs = _blocked_obs(front_m=4.0)
    on = DrivingStack(obs, StackConfig.from_legacy(tracker="analytic"))
    off = DrivingStack(obs, StackConfig.from_legacy(tracker="analytic", use_safety_filter=False))
    assert on.act()[1] < off.act()[1]  # obstacle 4 m ahead: only the filter brakes
    assert np.isfinite(on.act()).all()
