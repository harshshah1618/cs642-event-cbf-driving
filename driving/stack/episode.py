"""One closed-loop drive with the full stack: used by every stack row (roads and object scenes).

The same function runs
  * an ordinary SafeMetaDrive road (no placed object, full route), or
  * an unusual-object scene (one placed object; the drive ends `end_after_object` m past it),
with the object planner on or off, and the lane rule or an outside lane chooser.
"""

from __future__ import annotations

import math
from dataclasses import asdict

import numpy as np

LANE_DELTA = {"stay": 0, "left": -1, "right": 1}
CRASH_KEYS = ("crash_vehicle", "crash_object", "crash_human")


class _NoLane:
    lane = None


def run_drive(env, seed: int, *, checkpoint: str | None, stack: dict | None = None,
              objects=None, vlm=None, detector=None, lane_chooser=None, placements=(),
              render: bool = False, hi_res: bool = False, max_steps: int = 1000,
              end_after_object: float | None = None, initial_careful: bool = False) -> dict:
    """objects: EscalationConfig (None = object planner off). lane_chooser: callable(ctx) ->
    (action, probs, seconds); None = built-in lane rule. stack: extra stack options
    (UnifiedDrivingSystem names, e.g. use_safety_filter=False, decision_delay_steps=40)."""
    from metadrive.obs.state_obs import LidarStateObservation

    from driving.irregular.escalation import Escalation, EscalationConfig, capture_front_hi
    from driving.irregular.scene import place, placement_record, relative
    from driving.stack.objects import StackObjectDriver

    reset_out = env.reset(seed=seed)
    obs = reset_out[0] if isinstance(reset_out, tuple) else reset_out
    objs = [place(env, p) for p in placements]
    primary = next((o for o in objs if o is not None), None)
    lidar = None
    if isinstance(obs, dict) or np.asarray(obs).shape != (259,):
        lidar = LidarStateObservation(env.config)
        obs = lidar.observe(env.agent)
    options = dict(stack or {})
    if lane_chooser is not None:
        options["router"] = "external"
    driver = StackObjectDriver(obs, skill_checkpoint=checkpoint, legacy=False,
                               initial_careful=initial_careful, **options)
    system = driver.system
    overlay = next((p.overlay for p in placements if getattr(p, "overlay", None)), None)

    def weather(image, salt=0):
        if overlay is None:
            return image
        from driving.irregular.weather import OVERLAYS
        return OVERLAYS[overlay](image, seed=seed * 100000 + salt)

    def capture():
        if render:
            from driving.irregular.patchcore import front_view
            from driving.safemetadrive.camera_planner import capture as cam
            image, state = cam(env, driver)
            return weather(front_view(image), salt=env.engine.episode_step), state
        return None, dict(speed_mps=float(system.observation[3] * 81.0 - 1.0) / 3.6,
                          **driver.planner_feedback())

    esc = Escalation(objects or EscalationConfig(trigger="none"), vlm, detector,
                     hi_capture=(lambda: weather(capture_front_hi(env), salt=env.engine.episode_step))
                     if render and hi_res else None)

    lane_calls: list[dict] = []
    inflight = None
    cost, info, end_reason = 0.0, {}, "step_budget"
    crashes: set[str] = set()
    crash_steps = dict.fromkeys(CRASH_KEYS, 0)
    stopped_near = 0
    passed_while_stop = False
    min_gap, prev, pass_speed = math.inf, None, None
    step = 0
    for step in range(max_steps):
        now = step * 0.1
        truth = relative(env.agent, primary) if primary is not None else None
        esc.step(now, driver, truth, capture, step % esc.cfg.capture_every == 0)

        # Outside lane chooser: deliver a ready answer, then ask about a newly opened question.
        if lane_chooser is not None:
            if inflight is not None and now >= inflight["ready_at"]:
                system.deliver_decision(LANE_DELTA[inflight["action"]])
                lane_calls[-1]["lane_before"] = system.lanes.target
                inflight = None
            question = system.lane_question
            if question is not None and inflight is None:
                image = None
                if getattr(lane_chooser, "needs_image", False):
                    from driving.safemetadrive.camera_planner import capture as cam
                    image, _ = cam(env, _NoLane())
                gaps = system.lane_gaps_now()
                stopped_s = system.perception.stuck_steps * 0.1
                speed = float(max(0.0, system.observation[3] * 81.0 - 1.0) / 3.6)
                action, probs, seconds = lane_chooser(dict(
                    image=image, question=question, gaps=gaps, speed=speed, stopped_s=stopped_s,
                    env=env, seed=seed, call_index=len(lane_calls)))
                inflight = dict(action=action, ready_at=now + seconds)
                lane_calls.append(dict(t=round(now, 1), lane=question["lane"],
                                       n_lanes=question["n_lanes"], action=action,
                                       rule_choice=question["rule_choice"], seconds=round(seconds, 3),
                                       stuck=question["stuck"],
                                       gaps={k: [round(x, 1) for x in v] for k, v in gaps.items()}))

        changes_before = system.changes
        obs, _, terminated, truncated, info = env.step(driver.act())
        if lane_calls and lane_calls[-1].get("lane_before") is not None and "admitted" not in lane_calls[-1]:
            lane_calls[-1]["admitted"] = system.changes > changes_before
        driver.on_observation(lidar.observe(env.agent) if lidar is not None else obs)
        cost += float(info["cost"])
        for key in (*CRASH_KEYS, "out_of_road"):
            if info.get(key, False):
                crashes.add(key)
                if key in crash_steps:
                    crash_steps[key] += 1
        if truth is not None:
            after = relative(env.agent, primary)
            if abs(after["lateral"]) < 6 and after["forward"] > -2:
                min_gap = min(min_gap, after["forward"])
            if prev is not None and prev["forward"] > 0 >= after["forward"]:
                pass_speed = float(env.agent.speed)
                passed_while_stop = passed_while_stop or after["face"] == "stop"
            if 0 < after["forward"] < 40 and env.agent.speed < 0.5:
                stopped_near += 1
            prev = after
            if end_after_object is not None and after["forward"] < -end_after_object:
                end_reason = "passed_object"
                break
        if terminated or truncated:
            end_reason = "terminated" if terminated else "truncated"
            break
    success = bool(info.get("arrive_dest", False))
    return dict(
        seed=seed, steps=step + 1, end_reason=end_reason, success=success,
        zero_cost_success=success and cost == 0.0, cost=cost, touched=cost > 0,
        route_completion=float(info.get("route_completion", 0.0)), violations=sorted(crashes),
        crash=any(crash_steps.values()), passed_stop=passed_while_stop,
        seconds_stopped_near_object=stopped_near * 0.1, pass_speed=pass_speed,
        min_gap=None if math.isinf(min_gap) else min_gap,
        reached_object=prev is not None and prev["forward"] < 0,
        lane_changes=system.changes, reserve_steps=system.reserve_active_steps,
        placements=[placement_record(p) for p in placements],
        object_config=None if objects is None else asdict(objects),
        object_calls=[{k: v for k, v in c.items() if k != "ready_at"} for c in esc.calls],
        lane_calls=lane_calls, stack=system.config.to_dict())
