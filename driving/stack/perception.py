"""Shared sensing: decode the 259-dim observation, lane geometry, LiDAR gaps, object tracks.

Perception is not a layer: it is computed once per step and read by all three layers.
It holds only estimation state (front-car speed, how long we have been stopped, object tracks),
never decisions.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from driving.safemetadrive.lidar_driver import (
    _RAY_COS,
    _RAY_SIN,
    LIDAR_RANGE,
    CrossingTrafficGuard,
    DecodedObs,
    decode_observation,
)

STUCK_STEPS = 10   # stopped this long (1 s) counts as stuck
EGO_HALF_LEN = 2.25


def lane_centers(d: DecodedObs) -> list[float]:
    lw = d.road_width / d.n_lanes
    return [(i + 0.5) * lw for i in range(d.n_lanes)]


def nearest_lane(d: DecodedObs, centers: list[float]) -> int:
    return int(min(range(len(centers)), key=lambda i: abs(d.dist_left - centers[i])))


def road_points(d: DecodedObs):
    """Valid LiDAR hits in ego frame (x fwd, y right) and road frame (s along lane, d right)."""
    mask = d.lidar_m < (LIDAR_RANGE - 0.6)
    if not np.any(mask):
        empty = np.empty(0, dtype=np.float64)
        return empty, empty, empty, empty
    r = d.lidar_m[mask]
    x_ego = r * _RAY_COS[mask]
    y_ego_right = -r * _RAY_SIN[mask]
    ch, sh = math.cos(d.heading_err), math.sin(d.heading_err)
    s_lane = x_ego * ch - y_ego_right * sh
    d_right = x_ego * sh + y_ego_right * ch
    if math.isfinite(d.bend1_radius_m) and d.bend1_radius_m > 5.0:
        s_clip = np.clip(s_lane, -15.0, 35.0)
        d_right = d_right - d.bend1_dir * (s_clip * s_clip) / (2.0 * d.bend1_radius_m)
    return x_ego, y_ego_right, s_lane, d_right


def lane_gaps(d: DecodedObs, centers, s_lane, d_right) -> list[tuple[float, float]]:
    """Free distance (front, rear) in each lane, from LiDAR only."""
    gaps = []
    for c_left in centers:
        in_lane = np.abs(d_right - (c_left - d.dist_left)) < 1.50
        if not np.any(in_lane):
            gaps.append((LIDAR_RANGE, LIDAR_RANGE))
            continue
        s_hits = s_lane[in_lane]
        fwd, rear = s_hits[s_hits > 0.5], -s_hits[s_hits < -0.5]
        gaps.append((max(0.0, float(np.min(fwd)) - EGO_HALF_LEN) if fwd.size else LIDAR_RANGE,
                     max(0.0, float(np.min(rear)) - EGO_HALF_LEN) if rear.size else LIDAR_RANGE))
    return gaps


def nose_hazard(d: DecodedObs, x_ego, y_ego_right) -> float:
    """Distance to the nearest hit in the car's own forward swept box (cut-ins, direct hits)."""
    if x_ego.size == 0:
        return LIDAR_RANGE
    look_x = max(7.0, min(26.0, d.speed_mps * 2.2 + 4.0))
    half_w = 1.15 + 0.075 * np.clip(x_ego, 0.0, look_x)
    in_box = (x_ego > 0.3) & (x_ego < look_x) & (np.abs(y_ego_right) < half_w)
    if not np.any(in_box):
        return LIDAR_RANGE
    return max(0.0, float(np.min(x_ego[in_box])) - EGO_HALF_LEN)


@dataclass
class Scene:
    """Everything the layers may read about the current step."""
    d: DecodedObs
    centers: list[float]
    nearest_lane: int
    x_ego: np.ndarray
    y_ego_right: np.ndarray
    gaps: list[tuple[float, float]]
    stuck_steps: int
    tick: int

    @property
    def stuck(self) -> bool:
        return self.stuck_steps >= STUCK_STEPS


class Perception:
    def __init__(self, max_speed_kmh: float):
        self.max_speed = max_speed_kmh / 3.6
        self.stuck_steps = 0
        self.prev_front_gap: float | None = None
        self.front_speed = self.max_speed      # estimated speed of whatever is ahead in our target lane
        self.tracker = CrossingTrafficGuard()  # LiDAR object tracks (also used by the object planner)
        self.tick = 0

    def sense(self, observation) -> Scene:
        d = decode_observation(observation)
        centers = lane_centers(d)
        self.stuck_steps = self.stuck_steps + 1 if d.speed_mps < 0.8 else 0
        x_ego, y_ego_right, s_lane, d_right = road_points(d)
        return Scene(d, centers, nearest_lane(d, centers), x_ego, y_ego_right,
                     lane_gaps(d, centers, s_lane, d_right), self.stuck_steps, self.tick)

    def update_front_speed(self, scene: Scene, target_lane: int) -> float:
        """Smoothed speed of the obstacle ahead in the target lane; returns that lane's front gap."""
        cur_front = scene.gaps[target_lane][0]
        if (self.prev_front_gap is not None and cur_front < LIDAR_RANGE - 1.0
                and self.prev_front_gap < LIDAR_RANGE - 1.0):
            raw = scene.d.speed_mps + (cur_front - self.prev_front_gap) / 0.1
            raw = float(np.clip(raw, 0.0, self.max_speed))
            self.front_speed = 0.65 * self.front_speed + 0.35 * raw
        elif cur_front >= LIDAR_RANGE - 1.0:
            self.front_speed = self.max_speed
        self.prev_front_gap = cur_front
        return cur_front

    def lane_switched(self) -> None:
        """The target lane changed: the next front-gap difference is not a speed."""
        self.prev_front_gap = None

    def track_objects(self, scene: Scene) -> bool:
        """Advance LiDAR object tracking; True if a moving object is about to cross our path."""
        return self.tracker.update(scene.d)

    def static_objects(self):
        return self.tracker.static_objects()
