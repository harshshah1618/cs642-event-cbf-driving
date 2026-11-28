"""Every row of reports/FINAL-PLAN.md, on one stack, from one place.

CPU rows run here; GPU rows (camera + VLM/CLIP/OCR) are defined here too and run through
tools/final_stack_modal.py, which imports these definitions.

  PYTHONPATH=. .venv/bin/python tools/final_stack.py --maps dev --rows R2 R3      # smoke on dev maps
  PYTHONPATH=. .venv/bin/python tools/final_stack.py --maps final --cpu           # all final CPU rows, once
  PYTHONPATH=. .venv/bin/python tools/final_stack.py --report runs/final-stack/final
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
os.environ.setdefault("OMP_NUM_THREADS", "1")
ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

MAPS = {
    "dev": dict(roads=(100, 50), objects=(1000, 50)),
    # Same test maps as the earlier results: the stack decides exactly as the old system did
    # (tools/stack_parity*.py), so those results are reused and only new rows run here.
    "final": dict(roads=(2000, 200), objects=(3000, 100)),
}
DRIVER_SEEDS = (0, 1, 2)
LOCAL_PPO = "runs/safemetadrive/skills-v2-shielded/skills-v2-seed{}/ppo.zip"
SCENES = ("flagger", "billboard", "pedestrian-shoulder", "pedestrian-lane", "lane-closed",
          "wet-closed", "rain-clean", "clean")
# Object planner as in the frozen v3 object tests (PatchCore + LiDAR trigger, verified release).
OBJECTS_V3 = dict(trigger="novelty+lidar", verified_release=True)
LANE_VLM = dict(variant="v1", reason=True, lidar_text=True, front_only=True)  # chosen on dev frames


def row(name, kind, *, stack=None, objects=None, answerer=None, chooser=None, initial_careful=False,
        gpu=False, baseline=None, driver_seeds=DRIVER_SEEDS):
    return dict(name=name, kind=kind, stack=stack or {}, objects=objects, answerer=answerer,
                chooser=chooser, initial_careful=initial_careful, gpu=gpu, baseline=baseline,
                driver_seeds=driver_seeds)


ROWS = {
    # --- Roads -----------------------------------------------------------------------
    "R1": row("Full system", "roads", objects=OBJECTS_V3, answerer="vlm", gpu=True),  # 3 seeds
    "R2": row("Full system without object planner (reference)", "roads"),
    "R3": row("No crossing-traffic check", "roads", stack=dict(crossing_guard=False)),
    "R4": row("No safety filter", "roads", stack=dict(use_safety_filter=False)),
    "R5": row("No lane changes", "roads", stack=dict(router="none", option_reserve_m=0.0)),
    "R6": row("No steering smoothing", "roads", stack=dict(blend_steps=0)),
    "R7": row("Hand-written driver instead of PPO", "roads", stack=dict(driver="hand-written")),
    **{f"R{8 + 2 * i + j}": row(f"Answer delay {d} s, {'extra room' if r else 'no extra room'}", "roads",
                               stack=dict(decision_delay_steps=10 * d, option_reserve_m=6.5 if r else 0.0))
       for i, d in enumerate((1, 2, 4, 6, 8)) for j, r in enumerate((True, False))},
    # R18 (VLM, camera + LiDAR text) and R20 (VLM, camera only): reused from the earlier run,
    # PPO seed 0, maps 2000-2199 (reports/final/evidence/vlm-lanes-2000-2199.json.gz).
    "R18": row("Lane chooser: VLM (camera + LiDAR text)", "roads", chooser=dict(kind="model", **LANE_VLM),
               gpu=True, driver_seeds=(0,)),
    "R19": row("Lane chooser: text only (no image)", "roads",
               chooser=dict(kind="model", **LANE_VLM, text_only=True), gpu=True, driver_seeds=(0,)),
    "R20": row("Lane chooser: VLM, camera only", "roads",
               chooser=dict(kind="model", variant="v1", reason=True, front_only=True), gpu=True,
               driver_seeds=(0,)),
    # R21 (perfect-knowledge chooser) dropped: with a LiDAR filter it deadlocks rather than bounds
    # (truth says "lane clear" where LiDAR sees cones by the lane line, and the filter brakes).
    "R22": row("Lane chooser: random", "roads", chooser=dict(kind="random")),
    "B1": row("IDM (simulator object list)", "roads", baseline=("idm", {})),
    "B2": row("MetaDrive PPO expert", "roads", baseline=("upstream_expert", {})),
    # B3/B4 (PPO-Lag 1M, CPO 5M) are evaluated with tools/final_eval.py --baselines (native loop).
    # --- Objects ---------------------------------------------------------------------
    "O1": row("Full system (VLM)", "objects", objects=OBJECTS_V3, answerer="vlm", gpu=True,
              driver_seeds=(0,)),
    "O2": row("CLIP zero-shot", "objects", objects=OBJECTS_V3, answerer="clip", gpu=True,
              driver_seeds=(0,)),
    "O3": row("OCR (reads STOP / SLOW)", "objects", objects=OBJECTS_V3, answerer="ocr", gpu=True,
              driver_seeds=(0,)),
    "O4": row("Ignore objects", "objects"),
    "O5": row("Always careful", "objects", initial_careful=True),
    "O6": row("LiDAR: slow down for any new object", "objects",
              objects=dict(trigger="lidar", verified_release=True), answerer="fixed-careful"),
    "O7": row("LiDAR: stop for any new object", "objects",
              objects=dict(trigger="lidar", verified_release=True), answerer="fixed-stop"),
    "O8": row("Perfect labels (upper bound)", "objects",
              objects=dict(trigger="lidar", verified_release=True), answerer="oracle"),
}


def stack_options(r: dict) -> tuple[dict, bool]:
    """(stack keyword options, hand-written driver?)"""
    opts = dict(r["stack"])
    hand = opts.pop("driver", "ppo") == "hand-written"
    return opts, hand


def tasks_for(key: str, maps: str, driver_seeds=None, shard: int = 25) -> list[dict]:
    r = ROWS[key]
    driver_seeds = r["driver_seeds"] if driver_seeds is None else driver_seeds
    first, count = MAPS[maps][r["kind"]]
    seeds = list(range(first, first + count))
    shards = [seeds[i:i + shard] for i in range(0, len(seeds), shard)]
    if r["baseline"]:
        return [dict(key=key, maps=maps, driver_seed=None, seeds=s) for s in shards]
    scenes = SCENES if r["kind"] == "objects" else (None,)
    return [dict(key=key, maps=maps, driver_seed=d, scene=sc, seeds=s)
            for d in driver_seeds for sc in scenes for s in shards]


def make_answerer(name, scene, latency=0.2):
    from driving.irregular.escalation import FixedVLM, OracleVLM
    if name == "oracle":
        return OracleVLM(scene, latency=latency)
    if name and name.startswith("fixed-"):
        return FixedVLM(name.split("-", 1)[1], latency=latency)
    raise ValueError(f"{name} needs the GPU runner")


def make_chooser(spec):
    from driving.stack.choosers import RandomChooser
    if spec is None:
        return None
    if spec["kind"] == "random":
        return RandomChooser()
    raise ValueError(f"{spec['kind']} chooser needs the GPU runner")


def run_task(task: dict, ppo_path: str = LOCAL_PPO, gpu_parts=None) -> list[dict]:
    """One shard. gpu_parts: dict(vlm=..., detector=..., chooser=..., env_config=fn) from the GPU runner."""
    from driving.irregular.escalation import EscalationConfig, scene_placements
    from driving.irregular.scene import make_env
    from driving.safemetadrive.protocol import environment_config
    from driving.stack.episode import run_drive

    r = ROWS[task["key"]]
    started = time.monotonic()
    cfg = environment_config("validation")
    cfg.update(start_seed=min(task["seeds"]), num_scenarios=max(task["seeds"]) - min(task["seeds"]) + 1)
    if r["baseline"]:
        from safemetadrive_fair_benchmark import _run_group
        out = _run_group(dict(split_label=task["maps"], name=r["name"], policy=r["baseline"][0],
                              parameters=r["baseline"][1], start_seed=min(task["seeds"]),
                              num_scenarios=len(task["seeds"])))
        return [dict(e, key=task["key"], row=r["name"], driver_seed=None) for e in out["episodes"]]
    gpu_parts = gpu_parts or {}
    if gpu_parts.get("env_config"):
        cfg = gpu_parts["env_config"](cfg)
    env = make_env(cfg)
    opts, hand = stack_options(r)
    checkpoint = None if hand else ppo_path.format(task["driver_seed"])
    rows = []
    try:
        for seed in task["seeds"]:
            placements, max_steps, end_after = (), 1000, None
            if r["kind"] == "objects":
                placements = scene_placements(task["scene"], seed)
                max_steps = 300 if task["scene"] in ("clean", "rain-clean") else 600
                end_after = 20.0
            objects = EscalationConfig(**r["objects"]) if r["objects"] else None
            vlm = None
            if r["answerer"]:
                vlm = gpu_parts["vlm"] if r["gpu"] else make_answerer(r["answerer"], task.get("scene"))
            chooser = gpu_parts.get("chooser") if (r["gpu"] and r["chooser"]) else make_chooser(r["chooser"])
            res = run_drive(env, seed, checkpoint=checkpoint, stack=opts, objects=objects, vlm=vlm,
                            detector=gpu_parts.get("detector"), lane_chooser=chooser,
                            placements=placements, render=bool(r["gpu"]), hi_res=bool(r["gpu"]),
                            max_steps=max_steps, end_after_object=end_after,
                            initial_careful=r["initial_careful"])
            res.update(key=task["key"], row=r["name"], driver_seed=task["driver_seed"],
                       scene=task.get("scene"))
            rows.append(res)
    finally:
        env.close()
    for x in rows:
        x["shard_seconds"] = round(time.monotonic() - started)
    return rows


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--maps", choices=list(MAPS), default="dev")
    ap.add_argument("--rows", nargs="*", help="row keys (default: all CPU rows)")
    ap.add_argument("--driver-seeds", nargs="*", type=int, help="override each row's driver seeds")
    ap.add_argument("--limit", type=int, help="maps per row (smoke tests)")
    ap.add_argument("--workers", type=int, default=15)
    ap.add_argument("--out", default="runs/final-stack")
    ap.add_argument("--report")
    ap.add_argument("--collect", help="merge GPU shard files downloaded from the Modal volume")
    args = ap.parse_args()
    if args.collect:
        src = Path(args.collect)
        out = Path(args.out) / src.name
        out.mkdir(parents=True, exist_ok=True)
        for key_dir in sorted(p for p in src.iterdir() if p.is_dir()):
            rows = [x for f in sorted(key_dir.glob("*.json")) for x in json.loads(f.read_text())]
            (out / f"{key_dir.name}.json").write_text(json.dumps(rows))
        report(out)
        return
    if args.report:
        report(Path(args.report))
        return
    keys = args.rows or [k for k, r in ROWS.items() if not r["gpu"]]
    gpu = [k for k in keys if ROWS[k]["gpu"]]
    if gpu:
        raise SystemExit(f"GPU rows {gpu} run through tools/final_stack_modal.py (ask first)")
    tasks = []
    for k in keys:
        for t in tasks_for(k, args.maps, args.driver_seeds):
            if args.limit:  # smoke: first `limit` maps of the first shard of each group only
                if t["seeds"][0] != MAPS[args.maps][ROWS[k]["kind"]][0]:
                    continue
                t["seeds"] = t["seeds"][:args.limit]
            tasks.append(t)
    out = Path(args.out) / args.maps
    out.mkdir(parents=True, exist_ok=True)
    with ProcessPoolExecutor(args.workers) as pool:
        results = list(pool.map(run_task, tasks))
    by_key: dict[str, list] = {}
    for rows in results:
        for x in rows:
            by_key.setdefault(x["key"], []).append(x)
    for k, rows in by_key.items():
        (out / f"{k}.json").write_text(json.dumps(rows))
    report(out)


def report(root: Path) -> None:
    from stats import fmt_rate
    for f in sorted(root.glob("*.json"), key=lambda p: (p.stem[0], int(p.stem[1:]))):
        rows = json.loads(f.read_text())
        n = len(rows)
        if rows and rows[0].get("scene") is not None:
            viol = sum(bool(x["crash"] or x["passed_stop"]) for x in rows)
            fl = [x for x in rows if x["scene"] == "flagger"]
            print(f"{f.stem:4s} {rows[0]['row'][:48]:48s} n={n:5d} violations {fmt_rate(viol, n)}  "
                  f"past STOP {sum(x['passed_stop'] for x in fl)}/{len(fl)}")
        else:
            print(f"{f.stem:4s} {rows[0]['row'][:48]:48s} n={n:5d} finished {fmt_rate(sum(x['success'] for x in rows), n)}  "
                  f"clean {fmt_rate(sum(x['zero_cost_success'] for x in rows), n)}  "
                  f"touched {fmt_rate(sum(x['cost'] > 0 for x in rows), n)}")


if __name__ == "__main__":
    main()
