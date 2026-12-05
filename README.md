# What Does a Vision-Language Model Add to a Self-Driving Car?

**A controlled study of a fast–slow driving system in simulation.**
Akash Ravi, Harsh Shah, Ved Chadderwala · CSCI 642: Robotics + Machine Learning, Fall 2026

📄 **[Read the paper (PDF)](paper/main.pdf)** · 📊 [All final tables](reports/FINAL-RESULTS.md) · 🗂 [Raw per-drive results](reports/final/evidence/)

---

## In one paragraph

Vision-language models (VLMs) can look at a road scene and suggest what to do, but they take
half a second to several seconds per answer. That is too slow to steer a car. So a common design pairs a slow
VLM with fast controllers. We built such a system with three layers and measured what each
layer actually contributes. Every experiment uses the same system and changes exactly one thing.
**Short answer:** the fast safety layer does most of the work. The VLM helps in one place:
reading signs, such as a road worker's STOP sign. Use it occasionally, and keep it behind a fast
safety layer.

## The system

![The three layers](paper/figures/fig1_architecture.png)

The car sees only its own sensors: 240 LiDAR distances plus its speed, heading, the road edges and
the next bends, every 0.1 s. A front camera image is rendered only when the VLM is asked. Nothing
reads the simulator's list of objects.

| Layer | Speed | What it does | Code |
|---|---|---|---|
| **1. Safety filter** | every 0.1 s | Limits speed so the car can always stop 3.2 m behind what is ahead (36 km/h cap). Waits 6.5 m further back while a lane decision is pending. Yields to crossing traffic, steers back from road edges, re-checks the gap before a lane change. | [`driving/stack/safety_filter.py`](driving/stack/safety_filter.py) |
| **2. Driver** | every 0.1 s | A small PPO network (64×64) maps 12 numbers to steering and throttle. Trained *inside* the filter: 30k steps of imitation, then 500k PPO steps. | [`driving/stack/drivers.py`](driving/stack/drivers.py), [training](tools/safemetadrive_train_skills_v2.py) |
| **3. Planner** | only when asked | **Which lane?** when the lane is blocked: a two-line rule by default, or the VLM. **What about this object?** when a new object appears (PatchCore image-anomaly detector or LiDAR): Qwen3-VL-8B, zero-shot, answers continue / careful / stop / left / right. Answers take effect only after the model's real thinking time. | [`driving/stack/planner.py`](driving/stack/planner.py), [`object_answerers.py`](driving/stack/object_answerers.py), [`choosers.py`](driving/stack/choosers.py) |

The whole loop is in [`driving/stack/system.py`](driving/stack/system.py), and one drive is in
[`driving/stack/episode.py`](driving/stack/episode.py).

## Main results

Simulator: [SafeMetaDrive](https://github.com/metadriverse/metadrive). Every route number builds a
new random road, with traffic and broken-down cars, cones and warning triangles in the lanes. Training used routes 0–99,
tuning used development routes, and every final test was run **once** on routes we never used before:
2000–2199 for roads and 3000–3099 × 8 scenes for unusual objects. Brackets in the paper are 95% Wilson
intervals, and comparisons use exact McNemar tests on identical routes.

**1. On ordinary roads, the system beats standard baselines** (200 routes; 3 driver seeds where noted)

| Method | Finished | Touched something |
|---|---:|---:|
| **Ours: safety filter + PPO driver + lane rule** (3 seeds) | **98.0%** | **1.3%** |
| IDM (reads the simulator's exact object positions) | 85.0% | 20.5% |
| MetaDrive PPO expert | 55.0% | 45.0% |
| PPO-Lagrangian, 1M steps (3 seeds) | 52.7% | 58.7% |
| CPO, 5M steps (3 seeds) | 34.0% | 41.5% |

**2. The safety filter does most of the work.** Removing it raises contacts from 1.3% to 16.0%.
A hand-written driver inside the filter does about as well as PPO (96.0% finished, 4.0% touched, p = 0.11).
Without lane changes, only 55.5% of routes finish.

**3. Slow answers need extra room.** If the lane answer is held back by 6–8 s, waiting 6.5 m further
back keeps 95–97% of routes finishing, against 66–69% without it. The difference is already
significant at 2 s (p = 0.0013).

![Delay sweep](reports/final/delay-reserve-ppo.png)

**4. The VLM does not choose lanes better than a rule.** Rule: 99.5% finished. Random: 94.0%. VLM: 91.5%.
The VLM does no better with the camera only (94.5%) or with the LiDAR text only (92.5%).

**5. The VLM is the option that reads signs.** In scenes with a road worker holding STOP/SLOW, a pedestrian,
closed lanes, billboards and rain (800 drives):

| How unusual objects are handled | Violations | Drove past STOP | Needless stops |
|---|---:|---:|---:|
| **Ask the VLM (Qwen3-VL-8B)** | **2.6%** | 17 / 100 | 1.2% |
| CLIP zero-shot | 16.6% | 98 / 100 | 2.2% |
| OCR for STOP / SLOW | 16.8% | 98 / 100 | 1.2% |
| LiDAR: slow down for any new object | 13.0% | 99 / 100 | 0.8% |
| LiDAR: stop for any new object | 0.2% | 0 / 100 | 35.8% (stuck at every worker) |
| Perfect labels (upper bound) | 0.6% | 0 / 100 | 0.9% |

The cost: on ordinary roads, the VLM object planner lowers completion from 98.0% to 94.7%. Almost all
of the lost routes ended with the car stopped at a harmless object.

## Repository map

| Path | What is there |
|---|---|
| [`paper/`](paper/) | The paper ([`main.pdf`](paper/main.pdf), [`main.tex`](paper/main.tex)), figures and an Overleaf zip. |
| [`driving/stack/`](driving/stack/) | **The final system**: perception from LiDAR, safety filter, drivers, planner, object answerers. |
| [`driving/safemetadrive/`](driving/safemetadrive/) | SafeMetaDrive setup, the unified driving system, the VLM lane chooser (`vlm_lanes.py`). |
| [`driving/irregular/`](driving/irregular/) | Unusual-object scenes, props, weather, PatchCore trigger, the object VLM. |
| [`tools/final_stack.py`](tools/final_stack.py) | Defines and runs **every row of the final tables** (CPU rows locally). |
| [`tools/final_stack_modal.py`](tools/final_stack_modal.py) | The GPU rows (VLM, CLIP, OCR) on [Modal](https://modal.com). |
| [`tools/final_stack_report.py`](tools/final_stack_report.py) | Builds [`reports/FINAL-RESULTS.md`](reports/FINAL-RESULTS.md) with intervals and McNemar tests. |
| [`reports/final/evidence/`](reports/final/evidence/) | Raw per-drive records behind every table, with `SHA256SUMS`. |
| [`reports/FINAL-PLAN.md`](reports/FINAL-PLAN.md) | The frozen experiment plan, written before the final runs. |
| [`site/`](site/) | A small project web page (open `site/index.html`). |
| [`vlm-router/`](vlm-router/), [`modal/`](modal/) | Early phase: a LoRA-fine-tuned Qwen2.5-VL-3B lane router (see *How the project evolved*). |
| `tests/`, `configs/`, `models/` | Tests, YAML profiles and the earlier-study drivers. |

## Running it

```bash
uv venv && uv pip install -e ".[dev,metadrive]" stable-baselines3==2.3.2
.venv/bin/python -m metadrive.pull_asset          # simulator textures and models
make check                                        # lint, type checks, tests, smoke runs
```

**The final PPO drivers are not included in this repo.** Train them first. Each seed takes about
500k simulator steps on 8 CPU workers:

```bash
for s in 0 1 2; do
  PYTHONPATH=. .venv/bin/python tools/safemetadrive_train_skills_v2.py \
      --seed $s --output runs/safemetadrive/skills-v2-shielded/skills-v2-seed$s
done
```

Then run the CPU rows (filter, driver, lane rule, ablations, delay sweep):

```bash
PYTHONPATH=. .venv/bin/python tools/final_stack.py --maps dev --rows R2 R3 --limit 2   # quick smoke test
PYTHONPATH=. .venv/bin/python tools/final_stack.py --maps final                        # all final CPU rows
PYTHONPATH=. .venv/bin/python tools/final_stack.py --report runs/final-stack/final     # summarise them
```

The VLM, CLIP and OCR rows need a GPU. We ran them on Modal (L4 / A10G). The commands are in the
docstring of [`tools/final_stack_modal.py`](tools/final_stack_modal.py). They cost money, so start
with the smoke test listed there. Your numbers can differ slightly from ours, because retrained
drivers are not bit-identical.

## How the project evolved

We worked as a relay. One of us built on a branch, the next person checked that branch out and
continued on a new branch, and so on. `main` holds that whole chain, with every original commit and author kept:

1. **Nov 2–12: straight-road study.** PPO skills, a CBF-style shield and a camera router on
   hand-built roads. The write-up is the [early report](reports/milestone-report.pdf).
2. **Nov 10–15: LoRA VLM router and course milestone.** A Qwen2.5-VL-3B router fine-tuned to pick
   lanes when the lane is blocked. Its code is in [`vlm-router/`](vlm-router/) and [`modal/`](modal/) (branch `ved-testing`,
   merged into `main` as a side branch). These scripts import the older `event_cbf_driving`
   package, so run them from commit `27a7482`. The course milestone is [here](reports/milestone.pdf).
3. **Nov 18–20: SafeMetaDrive.** A move to a standard benchmark with safe-RL baselines and a
   held-out lane study (branch `harsh-testing-further-runs`). The handoff notes are in [`TEAMMATE_HANDOFF.md`](TEAMMATE_HANDOFF.md).
4. **Nov 21–26: unusual objects.** PatchCore trigger, zero-shot Qwen3-VL-8B and a screen of bigger VLMs
   (8B was the best at reading STOP up close) (branch `ved-irregular-escalation`).
5. **Nov 26–28: one final stack.** All layers in `driving/stack/`, one frozen plan, one final run,
   and the paper (branch `harsh-testing`).

Older reports are kept for the record:
- [older final report](reports/final-report.pdf), the straight-road study
- [plain-language findings](reports/FINDINGS.md)
- [result audits](reports/irregular/)
- [source history](HISTORY.md)

Do not cite numbers from those reports as the final results. The final results are in the paper
and [`reports/FINAL-RESULTS.md`](reports/FINAL-RESULTS.md).

## Limits

- Everything is in simulation, and the camera images are rendered, not real.
- The unusual-object scenes were designed by us.
- The latency was measured on cloud GPUs, not on car hardware.
- The VLM answers lane questions in about 1.9 s (median), because it writes a short reason first. It answers object questions in about 0.5 s, because it only scores the answer letters.

## Acknowledgements

- Simulator: [MetaDrive / SafeMetaDrive](https://github.com/metadriverse/metadrive).
- Safe-RL baselines: [OmniSafe](https://github.com/PKU-Alignment/omnisafe).
- PPO: [Stable-Baselines3](https://github.com/DLR-RM/stable-baselines3), and [CleanRL](https://github.com/vwxyzjn/cleanrl) for the earlier study (its notice is in [`driving/CLEANRL_LICENSE.txt`](driving/CLEANRL_LICENSE.txt)).
- VLM: [Qwen3-VL](https://github.com/QwenLM/Qwen3-VL).
- Anomaly trigger: PatchCore on DINOv2 features.
