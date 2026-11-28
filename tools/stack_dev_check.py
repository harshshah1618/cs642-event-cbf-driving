"""Measure the deliberate stack fixes (legacy=False vs legacy=True) on development maps only.

Roads: SafeMetaDrive maps 100-149, PPO driver seeds 0-2, lane rule.
Objects: unusual-object scenes on maps 1000-1049, PPO driver seed 0, CPU stand-in answers
(perfect labels, always stop) so no GPU is needed.

  PYTHONPATH=. .venv/bin/python tools/stack_dev_check.py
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

PPO = "runs/safemetadrive/skills-v2-shielded/skills-v2-seed{}/ppo.zip"
SCENES = ("flagger", "billboard", "pedestrian-shoulder", "pedestrian-lane", "lane-closed",
          "wet-closed", "rain-clean", "clean")


def road(task):
    from driving.safemetadrive.protocol import environment_config
    from driving.stack.system import DrivingStack, StackConfig
    from metadrive import SafeMetaDriveEnv

    cfg = environment_config("validation")
    cfg.update(start_seed=task["first"], num_scenarios=task["count"])
    env = SafeMetaDriveEnv(cfg)
    rows = []
    try:
        for seed in range(task["first"], task["first"] + task["count"]):
            obs, _ = env.reset(seed=seed)
            stack = DrivingStack(obs, StackConfig.from_legacy(
                tracker="ppo", skill_checkpoint=PPO.format(task["driver"]), legacy=task["legacy"]))
            cost, info = 0.0, {}
            while True:
                obs, _, term, trunc, info = env.step(stack.act())
                stack.on_observation(obs)
                cost += float(info["cost"])
                if term or trunc:
                    break
            ok = bool(info.get("arrive_dest", False))
            rows.append(dict(task, seed=seed, success=ok, clean=ok and cost == 0, touched=cost > 0))
    finally:
        env.close()
    return rows


def objects(task):
    from driving.irregular.escalation import run_episode, scene_placements
    from driving.irregular.scene import make_env

    from irregular_controls import arm_setup, env_config

    env = make_env(env_config(task["first"], task["count"]))
    rows = []
    try:
        for seed in range(task["first"], task["first"] + task["count"]):
            cfg, vlm, careful = arm_setup(task["arm"], task["scene"], 0.2)
            r = run_episode(env, seed, scene_placements(task["scene"], seed), cfg, vlm=vlm,
                            driver_kwargs=dict(skill_checkpoint=PPO.format(0), initial_careful=careful,
                                               legacy=task["legacy"]),
                            max_steps=300 if task["scene"] in ("clean", "rain-clean") else 600,
                            driver_kind="stack")
            crash = bool(r["crash_vehicle"] or r["crash_object"] or r["crash_human"])
            rows.append(dict(task, seed=seed, violation=crash or r["passed_stop"], crash=crash,
                             passed_stop=r["passed_stop"],
                             needless=r["seconds_stopped_near_object"] > 3.0 and task["scene"] in
                             ("billboard", "pedestrian-shoulder", "rain-clean", "clean")))
    finally:
        env.close()
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default="runs/dev/stack-fixes.json")
    args = ap.parse_args()
    road_tasks = [dict(kind="road", legacy=lg, driver=dr, first=f, count=10)
                  for lg in (True, False) for dr in range(3) for f in range(100, 150, 10)]
    obj_tasks = [dict(kind="objects", legacy=lg, arm=arm, scene=sc, first=f, count=10)
                 for lg in (True, False) for arm in ("oracle", "lidar-stop") for sc in SCENES
                 for f in range(1000, 1050, 10)]
    with ProcessPoolExecutor(args.workers) as pool:
        futs = [pool.submit(road, t) for t in road_tasks] + [pool.submit(objects, t) for t in obj_tasks]
        rows = [r for f in futs for r in f.result()]
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    Path(args.out).write_text(json.dumps(rows))

    def pct(xs):
        return f"{100 * sum(xs) / max(len(xs), 1):5.1f}%"

    print("ROADS (maps 100-149, PPO seeds 0-2)")
    for lg in (True, False):
        rs = [r for r in rows if r["kind"] == "road" and r["legacy"] == lg]
        print(f"  {'legacy' if lg else 'fixed '}  n={len(rs)}  finished {pct([r['success'] for r in rs])}"
              f"  clean {pct([r['clean'] for r in rs])}  touched {pct([r['touched'] for r in rs])}")
    print("OBJECTS (maps 1000-1049 x 8 scenes, PPO seed 0)")
    for arm in ("oracle", "lidar-stop"):
        for lg in (True, False):
            rs = [r for r in rows if r["kind"] == "objects" and r["arm"] == arm and r["legacy"] == lg]
            fl = [r for r in rs if r["scene"] == "flagger"]
            print(f"  {arm:10s} {'legacy' if lg else 'fixed '}  violations {pct([r['violation'] for r in rs])}"
                  f"  crashes {pct([r['crash'] for r in rs])}  drove past STOP {sum(r['passed_stop'] for r in fl)}/{len(fl)}"
                  f"  needless stops {pct([r['needless'] for r in rs if r['scene'] in ('billboard', 'pedestrian-shoulder', 'rain-clean', 'clean')])}")


if __name__ == "__main__":
    main()
