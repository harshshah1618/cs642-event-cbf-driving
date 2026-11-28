"""Layer 3: the planner. Decides *when* to ask and *what* to do; never touches the controls.

Lane choice
    Trigger: the target lane is blocked ahead (or the car is stuck), the car is settled in its
    lane, and the last lane decision is not too recent. The question offers only lanes that
    exist next to the car.
    Answer: from a lane chooser -- the built-in rule (most free space) or an outside chooser
    such as the VLM, answered later via `answer()`. Any answer can be delayed by a fixed
    number of steps (the controlled delay experiment). A lane change is carried out only if the
    safety filter's gap check passes at that moment.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LaneConfig:
    lane_changes: bool = True        # False: never change lanes (ablation)
    chooser: str = "rule"            # "rule" or "external" (answered by an outside chooser)
    delay_steps: int = 0             # controlled extra delay before an answer takes effect
    change_period: int = 10          # steps between lane decisions


class LanePlanner:
    def __init__(self, cfg: LaneConfig):
        self.cfg = cfg
        self.target: int | None = None
        self.prev_n_lanes: int | None = None
        self.pending: int | None = None       # lane chosen, waiting for its delay to pass
        self.pending_ready_tick = -1
        self.last_change_tick = -100
        self.changes = 0
        self.request: dict | None = None      # open question for an outside chooser
        self.waiting = False                  # True while that question is unanswered
        self.enabled = cfg.lane_changes       # the object planner may suspend lane changes

    @property
    def decision_pending(self) -> bool:
        return self.pending is not None or self.waiting

    def sync(self, scene) -> None:
        """Keep the target lane valid when the road changes."""
        n = scene.d.n_lanes
        if self.target is None or self.prev_n_lanes != n:
            self.target = scene.nearest_lane
            self.pending = None
            self.request = None   # lane numbers changed: an open question is stale
            self.waiting = False
            self.prev_n_lanes = n
        else:
            self.target = max(0, min(n - 1, self.target))

    def answer(self, delta: int, tick: int) -> None:
        """Outside chooser's answer to the open question: -1 left, +1 right, 0 stay."""
        req = self.request
        self.waiting = False
        self.request = None
        if req is None:
            return
        if delta:
            self.pending = req["lane"] + int(delta)
            self.pending_ready_tick = tick
        else:
            self.last_change_tick = tick

    def _switch(self, lane: int, tick: int, perception) -> None:
        self.target = lane
        self.changes += 1
        self.last_change_tick = tick
        perception.lane_switched()

    def step(self, scene, cur_front: float, perception, safety) -> None:
        d, tick, gaps = scene.d, scene.tick, scene.gaps
        offset = scene.centers[self.target] - d.dist_left
        settled = abs(offset) < (1.9 if scene.stuck else 0.90)  # stuck: may replan mid-move

        # 1. A chosen lane whose delay has passed: carry it out if the filter's gap check passes.
        if self.pending is not None and tick >= self.pending_ready_tick:
            cand = max(0, min(d.n_lanes - 1, self.pending))
            if cand != self.target and settled and safety.admit(cand, gaps, d.speed_mps,
                                                                 relaxed=scene.stuck):
                self._switch(cand, tick, perception)
            self.pending = None

        # 2. Trigger: blocked or stuck, settled, nothing open, not too soon after the last decision.
        blocked = cur_front < max(26.0, d.speed_mps * 2.8) or scene.stuck
        period = 5 if scene.stuck_steps >= 15 else self.cfg.change_period
        if not (self.enabled and settled and self.pending is None and not self.waiting
                and tick - self.last_change_tick >= period and blocked):
            return
        options = [c for c in (self.target - 1, self.target + 1) if 0 <= c < d.n_lanes]
        rule = self.rule_choice(scene, cur_front, options, safety)
        if self.cfg.chooser == "external":
            if options:
                self.request = dict(tick=tick, lane=self.target, n_lanes=d.n_lanes,
                                    rule_choice=rule - self.target, front_gap=float(cur_front),
                                    stuck=scene.stuck)
                self.waiting = True
        elif rule != self.target:
            if self.cfg.delay_steps <= 0:
                self._switch(rule, tick, perception)
            else:
                self.pending = rule
                self.pending_ready_tick = tick + self.cfg.delay_steps

    def rule_choice(self, scene, cur_front: float, options, safety) -> int:
        """The built-in rule: move to the neighbouring lane with clearly more free space."""
        d, gaps = scene.d, scene.gaps
        best, best_score = self.target, min(cur_front, 45.0)
        for cand in options:
            if not safety.admit(cand, gaps, d.speed_mps, relaxed=scene.stuck):
                continue
            bonus = 0.0
            if scene.stuck:  # prefer a lane that leads toward an even clearer outer lane
                far = cand + (cand - self.target)
                if 0 <= far < d.n_lanes and gaps[far][0] > 20.0:
                    bonus = 8.0
            if gaps[cand][0] + bonus > best_score + (2.0 if scene.stuck else 6.0):
                best, best_score = cand, gaps[cand][0] + bonus
        return best
