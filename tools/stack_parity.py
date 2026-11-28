"""Exact-parity check: the new driving stack must produce the same actions as the old system.

Drives development maps with the old UnifiedDrivingSystem, records every observation and action,
then replays the same observations into driving.stack.DrivingStack and compares actions bit for
bit. Identical actions on identical inputs at every step means identical closed-loop drives.

  PYTHONPATH=. .venv/bin/python tools/stack_parity.py --seeds 100 105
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

PPO0 = "runs/safemetadrive/skills-v2-shielded/skills-v2-seed0/ppo.zip"
PPO = dict(tracker="ppo", skill_checkpoint=PPO0)
CONFIGS = {
    "hand-written": dict(tracker="analytic"),
    "ppo": PPO,
    "ppo no crossing": {**PPO, "crossing_guard": False},
    "ppo no filter": {**PPO, "use_safety_filter": False},
    "ppo no lane changes": {**PPO, "router": "none", "option_reserve_m": 0.0},
    "ppo no blending": {**PPO, "blend_steps": 0},
    "ppo delay 4s reserve": {**PPO, "decision_delay_steps": 40},
    "ppo delay 4s no reserve": {**PPO, "decision_delay_steps": 40, "option_reserve_m": 0.0},
    "ppo external chooser": {**PPO, "router": "external"},
    "hand-written external chooser": dict(tracker="analytic", router="external"),
}
ANSWER_DELAY = 15  # steps; the stand-in outside chooser answers with the rule's choice


def _drive(name: str, seed: int) -> dict:
    import numpy as np
    from driving.safemetadrive.protocol import environment_config
    from driving.safemetadrive.unified import UnifiedDrivingSystem
    from driving.stack.system import DrivingStack, StackConfig
    from metadrive import SafeMetaDriveEnv

    params = CONFIGS[name]
    cfg = environment_config("validation")
    cfg.update(start_seed=seed, num_scenarios=1)
    env = SafeMetaDriveEnv(cfg)
    try:
        obs, _ = env.reset(seed=seed)
        old = UnifiedDrivingSystem(obs, **params)
        new = DrivingStack(obs, StackConfig.from_legacy(**dict(params)))
        external = params.get("router") == "external"
        inflight_old = inflight_new = None
        steps = mismatches = 0
        first = None
        for step in range(1000):
            if external:  # same stand-in chooser on both sides
                if inflight_old and step >= inflight_old[0]:
                    old._core.deliver_decision(inflight_old[1])
                    inflight_old = None
                if inflight_new and step >= inflight_new[0]:
                    new.deliver_decision(inflight_new[1])
                    inflight_new = None
                if old._core.awaiting_decision and inflight_old is None:
                    inflight_old = (step + ANSWER_DELAY, old._core.decision_request["rule_choice"])
                if new.lane_question is not None and inflight_new is None:
                    inflight_new = (step + ANSWER_DELAY, new.lane_question["rule_choice"])
                if (inflight_old is None) != (inflight_new is None) or (
                        inflight_old and inflight_old != inflight_new):
                    mismatches += 1
                    first = first or dict(step=step, what="lane question", old=inflight_old, new=inflight_new)
            a_old = old.act()
            a_new = new.act()
            if a_old != a_new:
                mismatches += 1
                if first is None:
                    first = dict(step=step, old=a_old, new=a_new)
            obs, _, term, trunc, info = env.step(a_old)
            old.on_observation(obs)
            new.on_observation(obs)
            steps += 1
            if term or trunc:
                break
        counters = dict(changes=(old.changes, new.changes),
                        interventions=(old.interventions, new.interventions),
                        reserve=(old.reserve_active_steps, new.reserve_active_steps))
        counters_ok = all(a == b for a, b in counters.values())
        return dict(config=name, seed=seed, steps=steps, mismatches=mismatches, first=first,
                    counters=counters, counters_ok=counters_ok,
                    success=bool(info.get("arrive_dest", False)), _np=np.__version__)
    finally:
        env.close()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", nargs=2, type=int, default=[100, 105])
    ap.add_argument("--workers", type=int, default=14)
    ap.add_argument("--out")
    args = ap.parse_args()
    jobs = [(n, s) for n in CONFIGS for s in range(*args.seeds)]
    with ProcessPoolExecutor(args.workers) as pool:
        rows = list(pool.map(_drive, *zip(*jobs, strict=True)))
    bad = [r for r in rows if r["mismatches"] or not r["counters_ok"]]
    for name in CONFIGS:
        rs = [r for r in rows if r["config"] == name]
        print(f"{name:32s} drives {len(rs)}  steps {sum(r['steps'] for r in rs):6d}  "
              f"mismatched drives {sum(1 for r in rs if r['mismatches'] or not r['counters_ok'])}")
    for r in bad[:10]:
        print("MISMATCH", json.dumps({k: v for k, v in r.items() if k != "_np"}))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))
    print("PARITY OK" if not bad else f"PARITY FAILED in {len(bad)} drives")
    sys.exit(1 if bad else 0)


if __name__ == "__main__":
    main()
