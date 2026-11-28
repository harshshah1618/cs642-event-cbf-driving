# Frozen final plan (one stack, fresh maps)

Written 2026-11-28, before any run on the maps below. Change nothing here after a final run starts.

## The stack (identical in every row unless the row says otherwise)

| Layer | Setting | Source of truth |
|---|---|---|
| Perception | 259-dim observation only (LiDAR + car sensors); camera only when the VLM is asked | `driving/stack/perception.py` |
| 1. Safety filter | on; crossing-traffic check on; 3.2 m clearance; 6.5 m extra room while a lane decision is pending; road-edge guard 1.65 m; **max speed 36 km/h** | `driving/stack/safety_filter.py` |
| 2. Driver | shielded PPO v2 (12 features, 30k copy + 500k PPO inside the filter), **seeds 0, 1, 2** | `driving/stack/drivers.py`, weights `skills-v2-shielded/skills-v2-seed{0,1,2}/ppo.zip` |
| 3. Planner, lanes | built-in rule (most free space); answer delay 0 | `driving/stack/planner.py` |
| 3. Planner, objects | Qwen3-VL-8B-Instruct, frozen; PatchCore + LiDAR trigger; verified release (v3 prompt, unchanged) | `driving/stack/objects.py`, `driving/irregular/escalation.py`, `driving/irregular/vlm.py` |
| Wiring | perception -> planner -> filter -> driver -> filter; `StackConfig(legacy=False)` | `driving/stack/system.py` |

Behaviour equals the old system exactly in `legacy=True` (tools/stack_parity*.py: 0 differences in
~670k steps). `legacy=False` fixes, measured on development maps only: tools/stack_dev_check.py.

## Maps

| Use | Maps | Status |
|---|---|---|
| Training | 0-99 | used |
| Development (roads) | 100-149, 500-549, 600-649 | used |
| Development (objects) | 1000-1049 | used |
| Old final tests | 2000-2199 (roads), 3000-3099 (objects) | **seen; development history only** |
| **Final, roads** | **4000-4199** | untouched (checked: no code, report or run uses them) |
| **Final, objects** | **5000-5099 × 8 scenes** | untouched |

## Rows

All "ours" rows: PPO driver seeds 0-2 -> 600 road drives or 2,400 object drives per row.
Reported as the 3-seed mean (each seed in brackets); paired McNemar against the reference row.

### Roads (4000-4199)

| # | Row | Differs from the full system by | Compute |
|---|---|---|---|
| R1 | **Full system** | - | GPU |
| R2 | Full system without object planner (**reference** for R3-R16) | object planner off | CPU |
| R3 | No crossing-traffic check | | CPU |
| R4 | No safety filter | | CPU |
| R5 | No lane changes | | CPU |
| R6 | No steering smoothing | | CPU |
| R7 | Hand-written driver instead of PPO | driver | CPU |
| R8-R17 | Answer delay 1, 2, 4, 6, 8 s × extra room on / off (0 s = R2) | lane answer delay, extra room | CPU |
| R18 | Lane chooser: VLM (front camera + LiDAR text, v1 prompt) | lane chooser | GPU |
| R19 | Lane chooser: text-only (same model, same LiDAR text, no image) | lane chooser | GPU |
| R20 | Lane chooser: VLM, camera only | lane chooser | GPU |
| R21 | Lane chooser: perfect knowledge (simulator object positions; upper bound) | lane chooser | CPU |
| R22 | Lane chooser: random | lane chooser | CPU |
| B1 | IDM (simulator object list) | whole system | CPU |
| B2 | MetaDrive PPO expert | whole system | CPU |
| B3 | PPO-Lagrangian, 1M (3 seeds; 5M collapsed, see note) | whole system | CPU |
| B4 | CPO, 5M (3 seeds) | whole system | CPU |

Lane-chooser VLM rows report real answer time; its answer takes effect after that time.

### Objects (5000-5099 × 8 scenes)

| # | Row | Compute |
|---|---|---|
| O1 | **Full system** (VLM object planner) | GPU |
| O2 | CLIP zero-shot instead of the VLM (same trigger, same actions) | GPU or CPU |
| O3 | OCR: stop only if the word "STOP" is read (same trigger) | GPU or CPU |
| O4 | Ignore objects | CPU |
| O5 | Always careful | CPU |
| O6 | LiDAR: slow down for any new object | CPU |
| O7 | LiDAR: stop for any new object | CPU |
| O8 | Perfect labels (upper bound) | CPU |

Episodes end 20 m after the object (as before); scene metrics: violations, drove past STOP,
needless stops, stuck at the worker.

## Order

1. Local, free: implement R21, R22, O2, O3, stand-in tests; smoke-test every row on development maps.
2. **Development pilot (Modal, asks first):** R1 on roads 100-149 (PPO seed 0), to see how the
   VLM object planner behaves on ordinary roads (it fires ~4.5 times per drive at cones and
   broken-down cars; stand-in "stop" answers drop completion to 10%). No prompt changes are
   planned; if it fails badly, that is a result to report, decided before the final.
3. Final CPU rows locally, once.
4. **Final GPU rows (Modal, asks first)**, once.

## Notes

- Speed cap 36 km/h (chosen 2026-11-28): on development object scenes it gives 4/400 extra
  crashes vs 30 km/h (wet road closure, map 1029); roads were not significantly different.
- Safe RL budgets: PPO-Lag 1M and 5M, CPO 1M and 5M, 3 seeds each, OmniSafe; checkpoints chosen
  on development maps. PPO-Lag 5M (cost limit 1.0) learned to leave the road early (median test
  drive 149-192 steps, most drives end out-of-road with cost exactly 1); CPO 5M was still improving
  at its last epoch.
