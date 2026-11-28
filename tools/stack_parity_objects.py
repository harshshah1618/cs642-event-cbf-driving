"""Exact-parity check for unusual-object scenes: object planner on the new stack vs the old system.

Runs the old UnifiedEscalatingDriver and the new StackObjectDriver side by side on the same drive
(a twin driver forwards every object-planner instruction to both and compares every action,
lane-change answer and lane report), with CPU stand-in answers: perfect labels, always stop,
always careful, never careful, careful from the start. (Rerunning an episode is not bit-repeatable
in MetaDrive with placed objects, so drives must be compared in lockstep, not row by row.)

  PYTHONPATH=. .venv/bin/python tools/stack_parity_objects.py --seeds 1000 1005
"""

from __future__ import annotations

import argparse
import json
import os
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))

SCENES = ("flagger", "billboard", "pedestrian-shoulder", "pedestrian-lane", "lane-closed",
          "wet-closed", "rain-clean", "clean")
ARMS = ("oracle", "lidar-stop", "lidar-careful", "normal", "careful")
DRIVERS = {"hand-written": None, "ppo": "runs/safemetadrive/skills-v2-shielded/skills-v2-seed0/ppo.zip"}


from driving.stack.objects import StackObjectDriver as NEW_DRIVER  # noqa: E402  (before patching)

MISMATCHES: list = []


class Twin:
    """Object-planner driver interface backed by both systems; acts with the old one."""

    def __init__(self, obs, **kw):
        from driving.irregular.escalation import UnifiedEscalatingDriver
        self.a, self.b = UnifiedEscalatingDriver(obs, **kw), NEW_DRIVER(obs, **kw)
        self.steps = 0

    def _check(self, what, x, y):
        if x != y:
            MISMATCHES.append(dict(step=self.steps, what=what, old=repr(x), new=repr(y)))

    def __setattr__(self, k, v):
        if k in ("hold", "careful", "planner", "lane"):
            setattr(self.a, k, v)
            setattr(self.b, k, v)
        else:
            object.__setattr__(self, k, v)

    def __getattr__(self, k):
        if k in ("hold", "careful", "planner", "lane"):
            return getattr(self.a, k)
        raise AttributeError(k)

    @property
    def interventions(self):
        self._check("interventions", self.a.interventions, self.b.interventions)
        return self.a.interventions

    @property
    def object_tracker(self):
        ta, tb = self.a.system._core.crossing, self.b.object_tracker
        self._check("tracks", [(t["id"], t["age"], t["p"].tolist()) for t in ta.tracks],
                    [(t["id"], t["age"], t["p"].tolist()) for t in tb.tracks])
        return ta

    def planner_feedback(self):
        fa, fb = self.a.planner_feedback(), self.b.planner_feedback()
        self._check("feedback", fa, fb)
        return fa

    def synchronize_lane(self):
        pass

    def on_observation(self, obs):
        self.a.on_observation(obs)
        self.b.on_observation(obs)

    def apply_intent(self, delta, careful, capture_lane):
        ra, rb = self.a.apply_intent(delta, careful, capture_lane), self.b.apply_intent(delta, careful, capture_lane)
        self._check("apply_intent", ra, rb)
        return ra

    def act(self):
        xa, xb = self.a.act(), self.b.act()
        self._check("action", xa, xb)
        self.steps += 1
        return xa

    def close(self):
        pass


def _pair(task: dict) -> dict:
    import driving.stack.objects as objects
    from driving.irregular.escalation import run_episode, scene_placements
    from driving.irregular.scene import make_env

    from irregular_controls import arm_setup, env_config

    objects.StackObjectDriver = Twin  # run_episode(driver_kind="stack") now drives the twin
    MISMATCHES.clear()
    env = make_env(env_config(task["seed"], 1))
    try:
        cfg, vlm, careful = arm_setup(task["arm"], task["scene"], 0.2)
        row = run_episode(
            env, task["seed"], scene_placements(task["scene"], task["seed"]), cfg, vlm=vlm,
            driver_kwargs=dict(skill_checkpoint=DRIVERS[task["driver"]], initial_careful=careful),
            max_steps=300 if task["scene"] in ("clean", "rain-clean") else 600, driver_kind="stack")
    finally:
        env.close()
    return dict(**task, same=not MISMATCHES, steps=row["steps"], calls=len(row["calls"]),
                first=MISMATCHES[0] if MISMATCHES else None, n_mismatch=len(MISMATCHES))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[1000, 1005])
    ap.add_argument("--workers", type=int, default=15)
    args = ap.parse_args()
    tasks = [dict(seed=s, scene=sc, arm=a, driver=dr) for s in range(*args.seeds)
             for sc in SCENES for a in ARMS for dr in DRIVERS]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_pair, tasks))
    bad = [r for r in rows if not r["same"]]
    print(f"{len(rows)} paired episodes, {sum(r['steps'] for r in rows)} steps, "
          f"{sum(r['calls'] for r in rows)} planner calls, {len(bad)} different")
    for r in bad[:8]:
        print("DIFF", json.dumps(r, default=str)[:600])
    print("PARITY OK" if not bad else "PARITY FAILED")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
