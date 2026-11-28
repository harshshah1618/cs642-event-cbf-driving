"""Layer 3, unusual objects: connects the object planner (driving.irregular.escalation.Escalation)
to the driving stack.

The object planner asks the VLM (or a stand-in) about an unusual object and answers with
continue / careful / stop / left / right. It acts only through planner-level levers:
  * hold (stop) and careful: speed constraints enforced by the stack;
  * left/right: a lane target, still subject to the safety filter's gap check;
  * suspending the lane rule while a lane answer from the object planner holds.
"""

from __future__ import annotations

from driving.stack.perception import Perception
from driving.stack.system import DrivingStack, StackConfig


class StackObjectDriver:
    """Same interface the object planner expects (as UnifiedEscalatingDriver), on the stack."""

    def __init__(self, observation, *, skill_checkpoint=None, initial_careful=False,
                 max_speed_kmh=None, legacy=True, **kwargs):
        # legacy=False: the same stack as every other experiment (36 km/h cap, fixed behaviour).
        tracker = "ppo" if skill_checkpoint else "analytic"
        if max_speed_kmh is None:
            max_speed_kmh = 30.0 if legacy else 36.0
        self.system = DrivingStack(observation, StackConfig.from_legacy(
            tracker=tracker, skill_checkpoint=skill_checkpoint, max_speed_kmh=max_speed_kmh,
            legacy=legacy, **kwargs))
        self.legacy = legacy
        self.hold = False
        self.careful = bool(initial_careful)
        self.planner = "rule"   # "external" while a left/right answer from the object planner holds
        self.lane = None

    @property
    def interventions(self) -> int:
        return self.system.interventions

    @property
    def object_tracker(self):
        """LiDAR object tracks, used by the object planner's LiDAR trigger."""
        return self.system.perception.tracker

    def _scene(self):
        # A fresh Perception so that looking does not advance the stack's own estimators.
        return Perception(self.system.config.safety.max_speed_kmh).sense(self.system.observation)

    def planner_feedback(self) -> dict:
        scene = self._scene()
        return dict(current_lane=scene.nearest_lane, target_lane=scene.nearest_lane,
                    lane_count=scene.d.n_lanes)

    def synchronize_lane(self) -> None:
        pass

    def on_observation(self, obs) -> None:
        self.system.on_observation(obs)

    def apply_intent(self, delta, careful, capture_lane) -> bool:
        scene = self._scene()
        lanes = self.system.lanes
        cur = lanes.target if lanes.target is not None else scene.nearest_lane
        target = cur + int(delta)
        if not (0 <= target < scene.d.n_lanes):
            return False
        if delta:
            if not self.system.safety.admit(target, scene.gaps, scene.d.speed_mps):
                return False
            if self.legacy:  # switched without restarting the front-speed estimate or cooldown
                lanes.target = target
                lanes.changes += 1
            else:
                lanes._switch(target, self.system.perception.tick, self.system.perception)
        self.careful = bool(careful)
        return True

    def act(self):
        # Lane changes run only if the stack allows them (ablation) and no object answer holds.
        self.system.lanes.enabled = self.system.config.lanes.lane_changes and self.planner == "rule"
        self.system.set_semantic_lease(stop=self.hold, careful=self.careful)
        return self.system.act()

    def close(self) -> None:
        pass
