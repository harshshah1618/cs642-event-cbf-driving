"""VLM lane planner: prompt/answer helpers and the external-planner hook in the safety filter."""

import numpy as np
from driving.safemetadrive.lidar_driver import LIDAR_RANGE, NUM_LIDAR, LidarOptionReserveDriver
from driving.safemetadrive.vlm_lanes import option_order, parse_reply, prompt, valid_actions


def test_valid_actions_never_leave_the_road():
    assert valid_actions(0, 1) == ["stay"]
    assert valid_actions(0, 2) == ["stay", "right"]
    assert valid_actions(1, 2) == ["stay", "left"]
    assert valid_actions(1, 3) == ["stay", "left", "right"]
    assert sorted(option_order(1, 3, seed=1)) == ["left", "right", "stay"]


def test_parse_reply_defaults_to_stay():
    order = ["stay", "left", "right"]
    assert parse_reply("Left lane is open.\nAnswer: B", order) == "left"
    assert parse_reply("Answer: **C**", order) == "right"
    assert parse_reply("I am not sure", order) == "stay"
    assert parse_reply("Answer: C", ["stay", "left"]) == "stay"  # letter not offered


def test_prompt_lists_only_offered_options():
    text = prompt(0, 2, 5.0, ["stay", "right"], variant="v1")
    assert "A. stay" in text and "B. change to the lane on the right" in text and "C." not in text


def _blocked_obs(front_m=12.0, speed_mps=3.0):
    """Two-lane road, ego in the left lane, an object ahead in the ego lane, right lane clear."""
    obs = np.zeros(259, dtype=np.float32)
    obs[0] = 1.75 / 18.0          # left edge distance (normalized as in decode_observation)
    obs[1] = 5.25 / 18.0          # right edge distance -> 7 m road, 2 lanes
    obs[2] = 0.5
    obs[3] = (speed_mps * 3.6 + 1.0) / 81.0
    obs[4] = 0.5
    obs[8] = 0.5
    obs[9] = obs[14] = 0.8
    obs[10] = obs[15] = 0.5
    lidar = np.ones(NUM_LIDAR)
    lidar[0] = front_m / LIDAR_RANGE  # ray 0 points straight ahead
    obs[19:] = lidar
    return obs


def test_external_planner_raises_a_request_and_keeps_the_reserve():
    obs = _blocked_obs()
    core = LidarOptionReserveDriver(obs, decision_delay_steps=0)
    core.external_planner = True
    for _ in range(3):
        core.on_observation(obs)
        core.act()
        if core.awaiting_decision:
            break
    assert core.awaiting_decision and core.decision_request is not None
    assert core.changes == 0                      # the built-in rule did not change lanes itself
    before = core.reserve_active_steps
    core.on_observation(obs)
    core.act()
    assert core.reserve_active_steps == before + 1  # reserve held while the answer is pending
    core.deliver_decision(0)                         # "stay"
    assert not core.awaiting_decision and core.pending_target is None


def test_lane_change_answer_goes_through_the_admission_gate():
    obs = _blocked_obs()
    core = LidarOptionReserveDriver(obs, decision_delay_steps=0)
    core.external_planner = True
    for _ in range(3):
        core.on_observation(obs)
        core.act()
    lane = core.decision_request["lane"]
    core.deliver_decision(+1 if lane == 0 else -1)
    assert core.pending_target is not None
    core.on_observation(obs)
    core.act()
    assert core.pending_target is None  # consumed: admitted or rejected by the fresh gap check
