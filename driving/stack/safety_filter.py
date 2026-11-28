"""Layer 1: the safety filter. It limits what the driver asks for and decides nothing.

Every 0.1 s it provides:
  * a safe speed: stop clearance behind whatever is ahead (plus extra room while a decision is
    pending), slow for bends, yield to crossing traffic, emergency stop for a direct hit;
  * a road-edge steering guard;
  * the gap check that a lane change must pass at the moment it is carried out.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from driving.stack.perception import Scene, nose_hazard

BRAKE = 4.2          # m/s^2 assumed braking for the stopping-distance cap
BORDER_MARGIN = 1.65  # m: steer back when closer than this to a road edge
BORDER_GAIN = 1.35


@dataclass
class FilterConfig:
    enabled: bool = True
    crossing_guard: bool = True
    clearance: float = 3.2         # m left in front of an obstacle when stopped
    reserve_m: float = 6.5         # m of extra room while a lane decision is pending
    headway: float = 1.15          # s
    lateral_accel: float = 2.0     # m/s^2 for bend speed
    max_speed_kmh: float = 36.0


def speed_to_throttle(target: float, speed: float) -> float:
    """Proportional throttle toward a target speed (also used as the throttle ceiling)."""
    err = target - speed
    if err >= 0:
        return float(np.clip(0.45 * err, 0.0, 0.85))
    return float(np.clip(0.75 * err, -1.0, 0.0))


class SafetyFilter:
    def __init__(self, cfg: FilterConfig):
        self.cfg = cfg
        self.interventions = 0
        self.reserve_active_steps = 0
        self.crossing_yield_steps = 0

    # --- lane changes ------------------------------------------------------------
    @staticmethod
    def admit(lane: int, gaps, speed: float, *, relaxed: bool = False) -> bool:
        """Is there room to move into `lane` right now (front and rear gaps)?"""
        front, rear = gaps[lane]
        if relaxed:
            min_front, min_rear = max(6.0, speed * 1.0 + 2.5), max(7.0, speed * 0.7 + 2.0)
        else:
            min_front, min_rear = max(9.5, speed * 1.2 + 3.0), max(9.5, speed * 0.85 + 2.0)
        return front >= min_front and rear >= min_rear

    def reserve(self, scene: Scene, *, lane_changes_allowed: bool, decision_pending: bool,
                in_transition: bool, cur_front: float, front_speed: float) -> float:
        """Extra room to keep while a lane decision is pending (or we sit behind a stopped object)."""
        c = self.cfg
        if (c.enabled and lane_changes_allowed and scene.d.n_lanes > 1 and not in_transition
                and c.reserve_m > 0.0
                and (decision_pending or (cur_front < 24.0 and front_speed < 3.0))):
            self.reserve_active_steps += 1
            return c.reserve_m
        return 0.0

    # --- speed -----------------------------------------------------------------------
    def bend_speed(self, d) -> float:
        cap = self.cfg.max_speed_kmh / 3.6
        a = self.cfg.lateral_accel
        if math.isfinite(d.bend1_radius_m):
            cap = min(cap, math.sqrt(a * max(6.0, d.bend1_radius_m)))
        dist_ckpt1 = math.hypot(d.ckpt1_fwd, d.ckpt1_left)
        if math.isfinite(d.bend2_radius_m) and dist_ckpt1 < max(30.0, d.speed_mps * 3.5):
            next_cap = math.sqrt(a * max(6.0, d.bend2_radius_m))
            cap = min(cap, math.sqrt(next_cap * next_cap + 2.0 * 2.6 * max(0.0, dist_ckpt1 - 6.0)))
        if d.ckpt1_fwd > 1.0:
            ratio = abs(d.ckpt1_left) / max(8.0, d.ckpt1_fwd)
            if ratio > 0.30:
                cap = min(cap, max(4.2, 10.0 - 6.5 * ratio))
        return cap

    def safe_speed(self, scene: Scene, *, target_lane: int, reserve_m: float, front_speed: float,
                   in_transition: bool, crossing_conflict: bool) -> float:
        """Highest speed that keeps the car able to stop in time. Without the filter: bend speed only."""
        c, d = self.cfg, scene.d
        cruise = self.bend_speed(d)
        speed = cruise
        if not c.enabled:
            return speed
        tgt_front = scene.gaps[target_lane][0]
        nose = nose_hazard(d, scene.x_ego, scene.y_ego_right)
        eff_front = min(tgt_front, nose)
        avail = max(0.0, eff_front - (c.clearance + reserve_m))
        fv = front_speed if eff_front == tgt_front else 0.0
        cap = -BRAKE * c.headway + math.sqrt((BRAKE * c.headway) ** 2 + fv * fv + 2.0 * BRAKE * avail)
        speed = min(speed, max(0.0, cap))
        yield_now = c.crossing_guard and crossing_conflict
        if yield_now:
            speed = 0.0
            self.crossing_yield_steps += 1
        if nose < max(2.8, d.speed_mps * 0.65):
            speed = 0.0                      # direct hit ahead
        elif in_transition and not yield_now and tgt_front > 8.0 and nose >= 2.8 and speed < 2.2:
            speed = 2.2                      # creep into a clear target lane instead of deadlocking
        if speed < cruise - 0.15:
            self.interventions += 1
        return speed

    # --- steering --------------------------------------------------------------------
    def guard_steer(self, d, steer: float) -> float:
        """Push away from a road edge closer than the margin (overrides the driver)."""
        if not self.cfg.enabled:
            return steer
        if d.dist_left < BORDER_MARGIN:
            steer = min(steer, -(BORDER_MARGIN - d.dist_left) * BORDER_GAIN)
        if d.dist_right < BORDER_MARGIN:
            steer = max(steer, (BORDER_MARGIN - d.dist_right) * BORDER_GAIN)
        return steer
