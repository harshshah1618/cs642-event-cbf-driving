"""Outside lane choosers for the planner's lane question (Layer 3 comparison rows).

Each chooser is called with the question context and returns (action, probs, seconds), where
action is "stay", "left" or "right" and seconds is how long the answer takes (it takes effect
only after that time). Only lanes that exist next to the car are offered.
"""

from __future__ import annotations

import random

from driving.safemetadrive.lidar_driver import LIDAR_RANGE


def offered(question) -> list[str]:
    lane, n = question["lane"], question["n_lanes"]
    return ["stay"] + (["left"] if lane > 0 else []) + (["right"] if lane < n - 1 else [])


class RandomChooser:
    """Floor: a uniformly random offered option, reproducible per map and question."""

    needs_image = False

    def __init__(self, seconds: float = 0.0):
        self.seconds = seconds

    def __call__(self, ctx):
        rng = random.Random(ctx["seed"] * 1000 + ctx["call_index"])
        action = rng.choice(offered(ctx["question"]))
        return action, {action: 1.0}, self.seconds


class PerfectChooser:
    """Upper bound on information: the same rule, but with free distances measured from the
    simulator's true object positions instead of LiDAR (privileged; comparison only)."""

    needs_image = False

    def __init__(self, seconds: float = 0.0, gain_m: float = 6.0):
        self.seconds, self.gain_m = seconds, gain_m

    @staticmethod
    def free_ahead(env) -> dict[int, float]:
        agent = env.agent
        lanes = list(agent.navigation.current_ref_lanes)
        others = [o for o in env.engine.get_objects().values()
                  if o is not agent and hasattr(o, "position")]
        free = {}
        for i, lane in enumerate(lanes):
            s0 = lane.local_coordinates(agent.position)[0]
            best = LIDAR_RANGE
            for o in others:
                s, lat = lane.local_coordinates(o.position)
                if abs(lat) < lane.width / 2 and 0.0 < s - s0 < best:
                    best = s - s0
            free[i] = best
        return free

    def __call__(self, ctx):
        q = ctx["question"]
        free = self.free_ahead(ctx["env"])
        lane = q["lane"]
        best, best_free = "stay", free.get(lane, LIDAR_RANGE)
        for action in offered(q)[1:]:
            cand = lane + (-1 if action == "left" else 1)
            if free.get(cand, 0.0) > best_free + self.gain_m:
                best, best_free = action, free[cand]
        return best, {best: 1.0}, self.seconds


class ModelChooser:
    """The VLM (or the same model without the image) answering the lane question.

    Wraps driving.safemetadrive.vlm_lanes.LanePlanner; the answer takes effect after the model's
    measured inference time (plus any configured extra delay).
    """

    def __init__(self, planner):
        self.planner = planner
        self.needs_image = not planner.cfg.text_only

    def __call__(self, ctx):
        q, c = ctx["question"], self.planner.cfg
        action, probs, seconds = self.planner(ctx["image"], q["lane"], q["n_lanes"], ctx["speed"],
                                              ctx["gaps"], ctx["stopped_s"])
        return action, probs, max(c.min_latency, seconds) + c.extra_delay
