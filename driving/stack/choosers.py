"""Outside lane choosers for the planner's lane question (Layer 3 comparison rows).

Each chooser is called with the question context and returns (action, probs, seconds), where
action is "stay", "left" or "right" and seconds is how long the answer takes (it takes effect
only after that time). Only lanes that exist next to the car are offered.
"""

from __future__ import annotations

import random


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
