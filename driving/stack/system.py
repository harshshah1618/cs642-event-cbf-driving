"""The one driving stack: perception -> planner -> safety filter -> driver, in a fixed order.

Each step (0.1 s):
  1. perception reads the 259-dim observation;
  2. the planner keeps its target lane valid and may decide (or ask) about lanes;
  3. the safety filter sets the extra room, the safe speed and the throttle ceiling;
  4. the driver proposes steering and throttle toward the target lane;
  5. the safety filter limits them (throttle ceiling, road-edge guard).
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

import numpy as np

from driving.stack.drivers import HandWrittenDriver, PPODriver
from driving.stack.perception import Perception
from driving.stack.planner import LaneConfig, LanePlanner
from driving.stack.safety_filter import FilterConfig, SafetyFilter, speed_to_throttle


@dataclass
class StackConfig:
    safety: FilterConfig = field(default_factory=FilterConfig)
    lanes: LaneConfig = field(default_factory=LaneConfig)
    driver: str = "ppo"                 # "ppo" or "hand-written"
    checkpoint: str | None = None       # PPO driver weights
    blend_steps: int = 6                # steering smoothing after a lane switch (0 = off)
    # legacy=True reproduces UnifiedDrivingSystem exactly (parity checks only). legacy=False fixes:
    #   * stop/careful from the object planner lower the safe speed, so the filter enforces them for
    #     every driver (before: with the PPO driver they only reached the network's input);
    #   * the filter acts last: steering smoothing happens before the road-edge guard.
    legacy: bool = False

    @classmethod
    def from_legacy(cls, **kw) -> StackConfig:
        """Map UnifiedDrivingSystem keyword arguments onto the stack configuration."""
        router = kw.pop("router", "event_lidar")
        if router not in ("event_lidar", "external", "none"):
            raise ValueError(f"router {router!r} is not part of the stack")
        safety = FilterConfig(
            enabled=kw.pop("use_safety_filter", True), crossing_guard=kw.pop("crossing_guard", True),
            clearance=kw.pop("clearance", 3.2), reserve_m=kw.pop("option_reserve_m", 6.5),
            headway=kw.pop("headway", 1.15), lateral_accel=kw.pop("lateral_accel", 2.0),
            max_speed_kmh=kw.pop("max_speed_kmh", 36.0))
        lanes = LaneConfig(lane_changes=router != "none",
                           chooser="external" if router == "external" else "rule",
                           delay_steps=kw.pop("decision_delay_steps", 0),
                           change_period=kw.pop("change_period", 10))
        tracker = kw.pop("tracker", "analytic")
        cfg = cls(safety=safety, lanes=lanes, legacy=kw.pop("legacy", True),
                  driver="ppo" if tracker == "ppo" else "hand-written",
                  checkpoint=kw.pop("skill_checkpoint", None), blend_steps=kw.pop("blend_steps", 6))
        for unused in ("use_viability_reserve", "expected_delay_s"):
            if kw.pop(unused, False):
                raise ValueError(f"{unused} is not part of the stack")
        if kw:
            raise ValueError(f"unknown options {sorted(kw)}")
        return cfg

    def to_dict(self) -> dict:
        return asdict(self)


class DrivingStack:
    """Receives only the 259-dim observation; returns [steer, throttle]."""

    def __init__(self, observation, config: StackConfig | None = None):
        self.config = config or StackConfig()
        c = self.config
        self.observation = np.asarray(observation, dtype=np.float32)
        self.perception = Perception(c.safety.max_speed_kmh)
        self.safety = SafetyFilter(c.safety)
        self.lanes = LanePlanner(c.lanes)
        if c.driver == "ppo":
            if not c.checkpoint:
                raise ValueError("the PPO driver needs a checkpoint")
            self.driver = PPODriver(c.checkpoint)
        elif c.driver == "hand-written":
            self.driver = HandWrittenDriver()
        else:
            raise ValueError(f"unknown driver {c.driver!r}")
        # Speed constraints from the object planner (enforced below).
        self.semantic_stop = False
        self.semantic_careful = False
        self.planner_calls = 0
        self._prev_target: int | None = None
        self._blend_left = 0
        self._blend_from = 0.0
        self._prev_steer = 0.0

    # Counters read by the evaluation loops
    @property
    def changes(self) -> int:
        return self.lanes.changes

    @property
    def interventions(self) -> int:
        return self.safety.interventions

    @property
    def reserve_active_steps(self) -> int:
        return self.safety.reserve_active_steps

    def on_observation(self, observation) -> None:
        self.observation = np.asarray(observation, dtype=np.float32)

    def set_semantic_lease(self, *, stop: bool = False, careful: bool = False) -> None:
        self.semantic_stop, self.semantic_careful = bool(stop), bool(careful)

    # --- outside lane chooser (e.g. the VLM) -------------------------------------------
    @property
    def lane_question(self) -> dict | None:
        """The open lane question, or None."""
        return self.lanes.request if self.lanes.waiting else None

    def deliver_decision(self, delta: int) -> None:
        self.lanes.answer(delta, self.perception.tick)

    def lane_gaps_now(self) -> dict:
        """(ahead, behind) free distance in the current target lane and its neighbours."""
        scene = Perception(self.config.safety.max_speed_kmh).sense(self.observation)
        cur = self.lanes.target if self.lanes.target is not None else scene.nearest_lane
        out = {"current": scene.gaps[cur]}
        if cur - 1 >= 0:
            out["left"] = scene.gaps[cur - 1]
        if cur + 1 < scene.d.n_lanes:
            out["right"] = scene.gaps[cur + 1]
        return out

    def act(self) -> list[float]:
        c = self.config
        p, lanes, safety = self.perception, self.lanes, self.safety

        # 1. Perception
        scene = p.sense(self.observation)
        d = scene.d
        crossing = p.track_objects(scene)

        # 2. Planner
        lanes.sync(scene)
        cur_front = p.update_front_speed(scene, lanes.target)
        before = (lanes.pending, lanes.changes)
        lanes.step(scene, cur_front, p, safety)
        if c.lanes.chooser == "rule" and ((before[0] is None and lanes.pending is not None)
                                          or (c.lanes.delay_steps <= 0 and lanes.changes > before[1])):
            self.planner_calls += 1

        # 3. Safety filter: extra room, safe speed, throttle ceiling
        offset = scene.centers[lanes.target] - d.dist_left
        in_transition = abs(offset) >= 0.90
        reserve = safety.reserve(scene, lane_changes_allowed=lanes.enabled,
                                 decision_pending=lanes.decision_pending, in_transition=in_transition,
                                 cur_front=cur_front, front_speed=p.front_speed)
        speed = safety.safe_speed(scene, target_lane=lanes.target, reserve_m=reserve,
                                  front_speed=p.front_speed, in_transition=in_transition,
                                  crossing_conflict=crossing)
        max_speed = c.safety.max_speed_kmh / 3.6
        if not c.legacy:  # planner speed constraints become part of the safe speed
            if self.semantic_careful:
                speed = min(speed, 0.7 * max_speed)
            if self.semantic_stop:
                speed = 0.0
        ceiling = speed_to_throttle(speed, d.speed_mps)

        # Steering smoothing window after a lane switch
        if self._prev_target is not None and lanes.target != self._prev_target and c.blend_steps > 0:
            self._blend_left = c.blend_steps
            self._blend_from = self._prev_steer
        self._prev_target = lanes.target

        # 4-5. Driver proposes, filter limits
        if not c.legacy:
            return self._act_fixed(d, offset, speed, ceiling)
        if isinstance(self.driver, PPODriver):
            # PARITY(legacy): target speed recovered from the ceiling; stop/careful only reach the
            # network's input, not the ceiling. Fixed in a separate, measured change.
            target = max(0.0, d.speed_mps + (ceiling / 0.45 if ceiling >= 0 else ceiling / 0.75))
            if self.semantic_careful:
                target = min(target, 0.7 * max_speed)
            if self.semantic_stop:
                target = 0.0
            steer, throttle = self.driver.act(d, offset, target, self._prev_steer)
            if c.safety.enabled:
                throttle = min(throttle, ceiling)
            steer = float(np.clip(safety.guard_steer(d, steer), -1.0, 1.0))
        else:
            steer = self.driver.steer(d, offset)
            steer = float(np.clip(safety.guard_steer(d, steer), -1.0, 1.0))
            self.driver.commit(steer)
            throttle = self.driver.throttle(d, speed)
            if self.semantic_careful and d.speed_mps > 0.7 * max_speed:
                throttle = min(throttle, -0.35)
            if self.semantic_stop:
                throttle = -1.0 if d.speed_mps > 0.2 else 0.0

        # PARITY(legacy): smoothing is applied after the filter's edge guard.
        if self._blend_left > 0 and c.blend_steps > 0:
            w = 1.0 - (self._blend_left / float(c.blend_steps + 1))
            steer = float(np.clip((1.0 - w) * self._blend_from + w * steer, -1.0, 1.0))
            self._blend_left -= 1
        self._prev_steer = steer
        p.tick += 1
        return [float(steer), float(throttle)]

    def _act_fixed(self, d, offset: float, speed: float, ceiling: float) -> list[float]:
        """Driver proposes (including its own smoothing); the safety filter has the last word."""
        c, safety = self.config, self.safety
        if isinstance(self.driver, PPODriver):
            # The network's speed input: the target implied by the ceiling, as in training.
            target = max(0.0, d.speed_mps + (ceiling / 0.45 if ceiling >= 0 else ceiling / 0.75))
            steer, throttle = self.driver.act(d, offset, target, self._prev_steer)
        else:
            steer = self.driver.steer(d, offset)
            throttle = self.driver.throttle(d, speed)
        if self._blend_left > 0 and c.blend_steps > 0:
            w = 1.0 - (self._blend_left / float(c.blend_steps + 1))
            steer = float(np.clip((1.0 - w) * self._blend_from + w * steer, -1.0, 1.0))
            self._blend_left -= 1
        if c.safety.enabled:
            throttle = min(throttle, ceiling)
        steer = float(np.clip(safety.guard_steer(d, steer), -1.0, 1.0))
        if isinstance(self.driver, HandWrittenDriver):
            self.driver.commit(steer)
        self._prev_steer = steer
        self.perception.tick += 1
        return [float(steer), float(throttle)]
