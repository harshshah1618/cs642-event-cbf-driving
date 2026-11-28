"""Modal jobs: Qwen3-VL-8B as the slow lane-change planner on SafeMetaDrive maps.

Every arm runs the unified system (LiDAR safety filter with crossing guard and turning-room
reserve, shielded PPO driver) in the same camera-enabled environment. Only the lane
planner differs: the built-in LiDAR gap rule, or the VLM answering stay/left/right with
its measured inference time as real latency (the car keeps driving while it thinks).

  .venv/bin/modal run tools/vlm_lanes_modal.py --stage smoke
  .venv/bin/modal run --detach tools/vlm_lanes_modal.py --stage dev     # maps 100-149
  .venv/bin/modal run --detach tools/vlm_lanes_modal.py --stage final   # maps 2000-2199, once
Results: volume cs642-irregular, lanes/<tag>/*.json
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("cs642-vlm-lanes")
volume = modal.Volume.from_name("cs642-irregular", create_if_missing=True)
DATA = "/data"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libegl1", "libglib2.0-0")
    .pip_install("numpy==1.26.4", "gymnasium==0.29.1", "pillow",
                 "metadrive-simulator @ git+https://github.com/metadriverse/metadrive.git@fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1")
    .run_commands("python -m metadrive.pull_asset")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==4.57.1", "scikit-learn",
                 "stable-baselines3==2.3.2")
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
          "P3D_DISPLAY": "p3headlessgl", "HF_HOME": f"{DATA}/hf", "TORCH_HOME": f"{DATA}/torch"})
    .add_local_dir(ROOT / "driving" / "safemetadrive", "/workspace/driving/safemetadrive",
                   ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_dir(ROOT / "driving" / "irregular", "/workspace/driving/irregular",
                   ignore=["**/__pycache__", "**/*.pyc"])
)

MODEL = "Qwen/Qwen3-VL-8B-Instruct"
DEV_SEEDS = list(range(100, 150))
FINAL_SEEDS = list(range(2000, 2200))


def _run(spec):
    import sys
    import time
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    from driving.safemetadrive.camera_planner import camera_config
    from driving.safemetadrive.protocol import environment_config
    from driving.safemetadrive.vlm_lanes import (
        LanePlanner,
        LanePlannerConfig,
        LaneVLM,
        run_lane_episode,
    )
    from metadrive import SafeMetaDriveEnv

    started = time.monotonic()
    seeds = spec["seeds"]
    cfg = environment_config("validation")
    cfg.update(start_seed=min(seeds), num_scenarios=max(seeds) - min(seeds) + 1)
    env = SafeMetaDriveEnv(camera_config(cfg))
    driver_kwargs = dict(spec.get("driver", {}))
    if driver_kwargs.get("skill_checkpoint"):
        driver_kwargs["skill_checkpoint"] = f"{DATA}/ppo/{driver_kwargs['skill_checkpoint']}"
    pcfg = LanePlannerConfig(**spec.get("planner_config", {}))
    planner = None if spec["arm"] == "rule" else LanePlanner(LaneVLM(MODEL), pcfg)
    if spec["arm"] == "frames":  # rule answers, but frames are rendered and saved at every question
        from driving.safemetadrive.vlm_lanes import RulePlanner
        planner = RulePlanner(latency=0.3)
    out = Path(f"{DATA}/lanes/{spec['tag']}")
    out.mkdir(parents=True, exist_ok=True)
    frame_dir = None
    if spec["arm"] == "frames":
        frame_dir = out / "frames"
        frame_dir.mkdir(exist_ok=True)
    name = f"{spec['arm']}-{seeds[0]}.json"
    rows = []
    try:
        for seed in seeds:
            row = run_lane_episode(env, seed, planner, pcfg, driver_kwargs, render=planner is not None,
                                   frame_dir=None if frame_dir is None else str(frame_dir))
            row.update(arm=spec["arm"], driver=spec.get("driver", {}))
            rows.append(row)
            print(json.dumps(dict(arm=spec["arm"], seed=seed, success=row["success"], cost=row["cost"],
                                  calls=len(row["calls"]), changes=row["lane_changes"],
                                  steps=row["steps"])), flush=True)
            (out / name).write_text(json.dumps(rows))
            volume.commit()
    finally:
        env.close()
    return dict(tag=spec["tag"], arm=spec["arm"], first=seeds[0], episodes=len(rows),
                wall_seconds=round(time.monotonic() - started))


@app.function(image=image, volumes={DATA: volume}, gpu=["L4", "A10G"], cpu=4, memory=32768,
              timeout=4 * 3600, max_containers=12)
def lanes_gpu(spec):
    return _run(spec)


def _screen(spec):
    """Score prompt variants on saved development frames; reference = the LiDAR gap rule."""
    import sys
    import time
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    from driving.safemetadrive.vlm_lanes import LanePlanner, LanePlannerConfig, LaneVLM
    from PIL import Image

    started = time.monotonic()
    root = Path(f"{DATA}/lanes/{spec['frames_tag']}")
    calls = [c for f in sorted(root.glob("frames-*.json")) for r in json.loads(f.read_text())
             for c in r["calls"] if c.get("frame")]
    vlm = LaneVLM(MODEL)
    results = []
    if spec.get("limit"):
        calls = calls[::max(1, len(calls) // spec["limit"])][:spec["limit"]]
    for name, pc in spec["variants"].items():
        planner = LanePlanner(vlm, LanePlannerConfig(**pc))
        for c in calls:
            image = Image.open(root / "frames" / c["frame"]).convert("RGB")
            gaps = {k: tuple(v) for k, v in c["gaps"].items()}
            action, probs, seconds = planner(image, c["lane"], c["n_lanes"], c["speed"], gaps,
                                             c.get("stopped_s", 0.0))
            results.append(dict(variant=name, frame=c["frame"], reply=getattr(planner, "last_reply", None), rule_choice=c["rule_choice"],
                                stuck=c["stuck"], gaps=c["gaps"], lane=c["lane"], n_lanes=c["n_lanes"],
                                action=action, probs=probs, seconds=seconds))
        print(f"{name}: {len(calls)} frames, {time.monotonic() - started:.0f} s", flush=True)
        out = Path(f"{DATA}/lanes/{spec['tag']}")
        out.mkdir(parents=True, exist_ok=True)
        (out / "screen.json").write_text(json.dumps(results))  # after every variant
        volume.commit()
    return dict(tag=spec["tag"], frames=len(calls), rows=len(results),
                wall_seconds=round(time.monotonic() - started))


@app.function(image=image, volumes={DATA: volume}, gpu=["L4", "A10G"], cpu=4, memory=32768,
              timeout=4 * 3600)
def screen_gpu(spec):
    return _screen(spec)


VARIANTS = {
    "v1-stack": dict(variant="v1"),
    "v2-stack": dict(variant="v2"),
    "v2-front": dict(variant="v2", front_only=True),
    "v3-stack": dict(variant="v3"),
    "v3-stack-lidar": dict(variant="v3", lidar_text=True),
    "v3-front-lidar": dict(variant="v3", lidar_text=True, front_only=True),
}


VARIANTS_REASON = {
    "r1-v1-stack": dict(variant="v1", reason=True),
    "r1-v3-stack": dict(variant="v3", reason=True),
    "r1-v3-stack-lidar": dict(variant="v3", reason=True, lidar_text=True),
    "r1-v1-front-lidar": dict(variant="v1", reason=True, lidar_text=True, front_only=True),
}


def _shards(seeds, size):
    return [seeds[i:i + size] for i in range(0, len(seeds), size)]


ARMS = {
    # name: planner config (None = built-in LiDAR gap rule)
    "rule": None,
    # Chosen on the 203 development decision frames (screen-dev, screen-reason, 2026-11-28):
    # letter-only answers ignore the scene (always stay, or always change); reasoning with the
    # front camera, the LiDAR lane distances as text and neutral wording agreed 85% with the rule.
    "vlm": dict(variant="v1", reason=True, lidar_text=True, front_only=True),
    "vlm-camera-only": dict(variant="v1", reason=True, front_only=True),
    "vlm-noreserve": dict(variant="v1", reason=True, lidar_text=True, front_only=True),
}


@app.local_entrypoint()
def main(stage: str = "smoke", seed_driver: int = 0, arms: str = "rule,vlm",
         tag: str = ""):
    driver = dict(tracker="ppo", skill_checkpoint=f"skills-v2-seed{seed_driver}.zip")
    if stage == "smoke":
        specs = [dict(tag="smoke", arm="vlm", seeds=[100, 101], driver=driver,
                      planner_config=ARMS["vlm"])]
    elif stage == "frames":
        specs = [dict(tag="frames-dev", arm="frames", seeds=s, driver=driver)
                 for s in _shards(DEV_SEEDS, 25)]
    elif stage == "screen":
        print(json.dumps(screen_gpu.remote(dict(tag=tag or "screen-dev", frames_tag="frames-dev",
                                                variants=VARIANTS))))
        return
    elif stage == "screen-reason":
        print(json.dumps(screen_gpu.remote(dict(tag=tag or "screen-reason", frames_tag="frames-dev",
                                                variants=VARIANTS_REASON, limit=60))))
        return
    elif stage == "dev":
        specs = [dict(tag=tag or f"dev-ppo{seed_driver}", arm=arm, seeds=s,
                      driver={**driver, **({"option_reserve_m": 0.0} if arm == "vlm-noreserve" else {})},
                      planner_config=ARMS[arm] or {})
                 for arm in arms.split(",") for s in _shards(DEV_SEEDS, 25)]
    elif stage == "final":
        specs = [dict(tag=tag or f"final-ppo{seed_driver}", arm=arm, seeds=s,
                      driver={**driver, **({"option_reserve_m": 0.0} if arm == "vlm-noreserve" else {})},
                      planner_config=ARMS[arm] or {})
                 for arm in arms.split(",") for s in _shards(FINAL_SEEDS, 25)]
    else:
        raise SystemExit(f"unknown stage {stage}")
    for result in lanes_gpu.map(specs, return_exceptions=True):
        print(json.dumps(result if isinstance(result, dict) else repr(result)), flush=True)
