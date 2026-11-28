# Frozen final plan (one stack, fresh maps)

Written 2026-11-28. Change nothing here after a paid run starts.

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

## Maps (revised 2026-11-28: reuse, do not rerun)

The stack makes exactly the same decisions as the old system (0 differences in ~670k steps), and
nothing was tuned on the test maps, so the earlier test results stay valid and are reused. Only
genuinely new rows run, on the same test maps.

| Use | Maps |
|---|---|
| Training | 0-99 |
| Development (roads) | 100-149, 500-549, 600-649 |
| Development (objects) | 1000-1049 |
| **Test, roads** | **2000-2199** |
| **Test, objects** | **3000-3099 × 8 scenes** |

## Rows

### Reused (already run on the test maps)

| Row | Source |
|---|---|
| R2 full system without object planner, PPO seeds 0-2 | `reports/final/evidence/safemetadrive-2000-2199.json.gz` |
| R3-R6 ablations, R8-R17 delay sweep, PPO seed 0 | same file |
| R7 hand-written driver; PPO from scratch | same file |
| R18 lane chooser VLM (camera + LiDAR text), R20 camera only, PPO seed 0 | `reports/final/evidence/vlm-lanes-2000-2199.json.gz` |
| B1 IDM, B2 MetaDrive PPO expert, B3 PPO-Lag 1M (3 seeds), B4 CPO 5M (3 seeds) | `safemetadrive-2000-2199.json.gz` (report the 3-seed mean) |

### New, free (local CPU, all 3 PPO seeds)

| Row | |
|---|---|
| R2-R17 on the new stack | seed 0 must reproduce the reused rows (a check); seeds 1-2 are new |
| R22 random lane chooser | new (R21 perfect-knowledge chooser dropped, see notes) |
| O4-O8 object-scene controls with the PPO driver at 36 km/h | the old ones used the hand-written driver at 30 km/h |

### New, paid (Modal GPU)

| Row | PPO seeds | Drives | Estimate |
|---|---|---:|---:|
| Development pilot: R1 on roads 100-149 | 0 | 50 | ~$1 |
| R1 full system on roads (object planner on) | **0, 1, 2** | 600 | ~$6 |
| R19 lane chooser, text only (no image) | 0 | 200 | ~$2 |
| O1 object scenes, VLM, PPO driver | 0 | 800 | ~$7 |
| O2 object scenes, CLIP zero-shot (T4) | 0 | 800 | ~$3 |
| O3 object scenes, OCR (T4) | 0 | 800 | ~$3 |
| Smoke tests | | | ~$1 |
| **Total** | | | **~$22** |

Paid rows other than R1 use one driver seed: they compare planners, and every planner gets the
same driver on the same maps.

## Order

1. Local, free: development run of the CPU rows; then the new CPU rows on the test maps.
2. **Development pilot (Modal, ask first).**
3. **Paid rows (Modal, ask first)**, once.

## Notes

- Speed cap 36 km/h (chosen 2026-11-28): on development object scenes it gives 4/400 extra
  crashes vs 30 km/h (wet road closure, map 1029); roads were not significantly different.
- Safe RL budgets: PPO-Lag 1M and 5M, CPO 1M and 5M, 3 seeds each, OmniSafe; checkpoints chosen
  on development maps. PPO-Lag 5M (cost limit 1.0) learned to leave the road early (median test
  drive 149-192 steps, most drives end out-of-road with cost exactly 1); CPO 5M was still improving
  at its last epoch.
- R21 (perfect-knowledge lane chooser) dropped after the development run: it is not an upper bound
  with a LiDAR safety filter. Where cones stand just across the lane line (2.25 m from our lane's
  centre), the truth says "our lane is clear" but LiDAR counts the cones in our lane, so the filter
  brakes and the car waits; the LiDAR rule moves away instead. (Also: LiDAR perception is
  conservative about objects near a lane line.)
- Bug found by the development run and fixed: the object-planner wrapper re-enabled lane changes
  every step, so "no lane changes" did nothing in the new runner (dev: 96% -> 50% finished after
  the fix; the earlier test result, 55.5%, came from the old code and is unaffected).
