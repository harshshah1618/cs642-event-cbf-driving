"""GPU rows of reports/FINAL-PLAN.md on Modal (camera + Qwen3-VL-8B / CLIP / OCR).

Row definitions, episode code and stack are the same files the CPU rows use (tools/final_stack.py,
driving/stack). Results are saved on the volume after every shard.

Ask before running anything here: every command below costs money.
  .venv/bin/modal run tools/final_stack_modal.py --maps dev --rows R1 --driver-seeds 0 --limit 2   # smoke
  nohup .venv/bin/modal run tools/final_stack_modal.py --maps dev --rows R1 --driver-seeds 0 &      # dev pilot
  nohup .venv/bin/modal run tools/final_stack_modal.py --maps final --rows R1 R18 R19 R20 O1 O2 O3 &
Keep the local client running (map() shards stop if it exits). Then:
  .venv/bin/modal volume get cs642-irregular final-stack/<maps> runs/final-stack-gpu/
  PYTHONPATH=. .venv/bin/python tools/final_stack.py --collect runs/final-stack-gpu/<maps> --out runs/final-stack
"""

import json
from pathlib import Path

import modal

ROOT = Path(__file__).resolve().parents[1]
app = modal.App("cs642-final-stack")
volume = modal.Volume.from_name("cs642-irregular", create_if_missing=True)
DATA = "/data"
MODEL = "Qwen/Qwen3-VL-8B-Instruct"

image = (
    modal.Image.debian_slim(python_version="3.11")
    .apt_install("git", "libgl1", "libegl1", "libglib2.0-0", "tesseract-ocr")
    .pip_install("numpy==1.26.4", "gymnasium==0.29.1", "pillow",
                 "metadrive-simulator @ git+https://github.com/metadriverse/metadrive.git@fe54b03327b14bcfc17a9a04b60c8abbee4d7ab1")
    .run_commands("python -m metadrive.pull_asset")
    .pip_install("torch==2.8.0", "torchvision==0.23.0", "transformers==4.57.1", "scikit-learn",
                 "stable-baselines3==2.3.2", "pytesseract==0.3.13")
    .env({"OPENBLAS_NUM_THREADS": "1", "OMP_NUM_THREADS": "1", "NVIDIA_DRIVER_CAPABILITIES": "all",
          "P3D_DISPLAY": "p3headlessgl", "HF_HOME": f"{DATA}/hf", "TORCH_HOME": f"{DATA}/torch"})
    .add_local_dir(ROOT / "driving", "/workspace/driving", ignore=["**/__pycache__", "**/*.pyc"])
    .add_local_file(ROOT / "tools" / "final_stack.py", "/workspace/tools/final_stack.py")
    .add_local_file(ROOT / "tools" / "stats.py", "/workspace/tools/stats.py")
)


def _gpu_parts(row: dict):
    from driving.irregular.escalation import PatchCoreDetector, VLMCaller, hi_res_camera_config
    from driving.safemetadrive.camera_planner import camera_config

    parts = dict(env_config=hi_res_camera_config if row["objects"] else camera_config)
    if row["objects"]:
        parts["detector"] = PatchCoreDetector(f"{DATA}/banks/dinov2_small-v1.pt")
    if row["answerer"] == "vlm":
        parts["vlm"] = VLMCaller(MODEL, "bfloat16")
    elif row["answerer"] == "clip":
        from driving.stack.object_answerers import ClipAnswerer
        parts["vlm"] = ClipAnswerer()
    elif row["answerer"] == "ocr":
        from driving.stack.object_answerers import OcrAnswerer
        parts["vlm"] = OcrAnswerer()
    if row["chooser"]:
        from driving.safemetadrive.vlm_lanes import LanePlanner, LanePlannerConfig, LaneVLM
        from driving.stack.choosers import ModelChooser
        spec = {k: v for k, v in row["chooser"].items() if k != "kind"}
        parts["chooser"] = ModelChooser(LanePlanner(LaneVLM(MODEL), LanePlannerConfig(**spec)))
    return parts


def _run(task):
    import sys
    sys.path[:0] = ["/workspace", "/workspace/tools"]
    from final_stack import ROWS, run_task

    row = ROWS[task["key"]]
    parts = _gpu_parts(row)
    rows = run_task(task, ppo_path=f"{DATA}/ppo/skills-v2-seed{{}}.zip", gpu_parts=parts)
    out = Path(f"{DATA}/final-stack/{task['maps']}/{task['key']}")
    out.mkdir(parents=True, exist_ok=True)
    name = f"d{task['driver_seed']}-{task.get('scene') or 'road'}-{task['seeds'][0]}.json"
    (out / name).write_text(json.dumps(rows, default=str))
    volume.commit()
    return dict(key=task["key"], file=name, drives=len(rows),
                seconds=rows[0]["shard_seconds"] if rows else 0)


@app.function(image=image, volumes={DATA: volume}, gpu=["L4", "A10G"], cpu=4, memory=32768,
              timeout=4 * 3600, max_containers=12)
def stack_gpu(task):
    return _run(task)


@app.function(image=image, volumes={DATA: volume}, gpu="T4", cpu=4, memory=16384,
              timeout=4 * 3600, max_containers=12)
def stack_small_gpu(task):
    """CLIP / OCR rows: no 8B model, so the cheapest GPU is enough (rendering + PatchCore)."""
    return _run(task)


@app.local_entrypoint()
def main(maps: str = "dev", rows: str = "R1", driver_seeds: str = "", limit: int = 0,
         skip_done: bool = False):
    import sys
    sys.path.insert(0, str(ROOT / "tools"))
    from final_stack import MAPS, ROWS, tasks_for

    keys = rows.replace(",", " ").split()
    bad = [k for k in keys if not ROWS[k]["gpu"]]
    if bad:
        raise SystemExit(f"{bad} are CPU rows: run them locally with tools/final_stack.py")
    tasks = []
    for k in keys:
        seeds = tuple(int(x) for x in driver_seeds.split(",")) if driver_seeds else None
        for t in tasks_for(k, maps, seeds):
            if limit:  # smoke: first `limit` maps of the first shard of each group only
                if t["seeds"][0] != MAPS[maps][ROWS[k]["kind"]][0]:
                    continue
                t["seeds"] = t["seeds"][:limit]
            tasks.append(t)
    if skip_done:  # resume: leave out shards whose result file is already on the volume
        done = set()
        for k in keys:
            try:
                done |= {(k, Path(e.path).name) for e in volume.listdir(f"final-stack/{maps}/{k}")}
            except Exception:  # noqa: BLE001 (folder not there yet)
                pass
        tasks = [t for t in tasks if (t["key"], f"d{t['driver_seed']}-{t.get('scene') or 'road'}-"
                                                f"{t['seeds'][0]}.json") not in done]
    print(f"{len(tasks)} shards, {sum(len(t['seeds']) for t in tasks)} drives", flush=True)
    small = [t for t in tasks if ROWS[t["key"]]["answerer"] in ("clip", "ocr")]
    big = [t for t in tasks if t not in small]
    for fn, ts in ((stack_gpu, big), (stack_small_gpu, small)):
        if ts:
            for result in fn.map(ts, return_exceptions=True):
                print(json.dumps(result if isinstance(result, dict) else repr(result)), flush=True)
