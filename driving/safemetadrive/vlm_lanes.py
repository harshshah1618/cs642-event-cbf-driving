"""A VLM as the slow lane-change planner of the unified system (SafeMetaDrive maps).

When the blocked-lane trigger fires (the lane ahead is close or stopped), the unified
system asks the VLM a single question: stay, change left, or change right. The VLM sees
the front and rear camera views (stacked, front on top) and a one-line description of
the car's lane position. Its answer arrives after the measured inference time, in
simulation time, so the car keeps driving (and the safety filter keeps its turning-room
reserve) while the model thinks. A lane change still has to pass the safety filter's
fresh LiDAR gap check on arrival; a rejected change is simply dropped.

Answers are read from the logits of the option letters (one forward pass per option
order, no free-text parsing) and averaged over two option orders to remove order bias.
"""

from __future__ import annotations

import math
import random
from dataclasses import asdict, dataclass

import numpy as np

LANE_ACTIONS = ("stay", "left", "right")
DELTA = {"stay": 0, "left": -1, "right": 1}
DESCRIPTIONS = {
    "stay": "stay in the current lane and keep following or waiting behind what is ahead",
    "left": "change to the lane on the left",
    "right": "change to the lane on the right",
}
LETTERS = "ABC"


def valid_actions(lane: int, n_lanes: int) -> list[str]:
    return [a for a in LANE_ACTIONS
            if not (a == "left" and lane <= 0) and not (a == "right" and lane >= n_lanes - 1)]


def option_order(lane: int, n_lanes: int, seed: int | None = None) -> list[str]:
    order = valid_actions(lane, n_lanes)
    if seed is not None:
        random.Random(seed).shuffle(order)
    return order


def lane_side(lane: int, n_lanes: int) -> str:
    if n_lanes <= 1:
        return "the only lane"
    if lane <= 0:
        return "the leftmost lane"
    if lane >= n_lanes - 1:
        return "the rightmost lane"
    return f"lane {lane + 1} from the left"


def gap_text(gaps: dict | None) -> str:
    """Optional LiDAR summary: free distance ahead/behind in each lane (metres)."""
    if not gaps:
        return ""
    parts = []
    for name in ("current", "left", "right"):
        g = gaps.get(name)
        if g is not None:
            parts.append(f"{name} lane: {g[0]:.0f} m free ahead, {g[1]:.0f} m free behind")
    return "LiDAR measurements (50 m range): " + "; ".join(parts) + ".\n"


SHORT = {
    "stay": "stay in the current lane",
    "left": "change to the lane on the left",
    "right": "change to the lane on the right",
}


def prompt(lane: int, n_lanes: int, speed_mps: float, order: list[str], gaps: dict | None = None,
           variant: str = "v1", front_only: bool = False, stopped_s: float = 0.0,
           text_only: bool = False) -> str:
    """Lane question. Variants are compared on development frames (tools/vlm_lanes_screen.py)."""
    desc = DESCRIPTIONS if variant == "v1" else SHORT
    options = "\n".join(f"{LETTERS[i]}. {desc[a]}" for i, a in enumerate(order))
    view = ("The image is the view from the car's forward-facing camera.\n" if front_only else
            "The image shows two camera views: the top part looks forward from the car and the "
            "bottom part looks backward.\n")
    if text_only:  # same question without a picture (the LiDAR text is the only information)
        view = "No camera image is available; use the measurements below.\n"
    situation = (f"The car is travelling at {speed_mps * 3.6:.0f} km/h in {lane_side(lane, n_lanes)} "
                 f"of a {n_lanes}-lane road. Something ahead in the car's lane is close or slow.\n")
    if variant in ("v3", "v4") and stopped_s >= 1.0:
        situation += f"The car has been stopped behind it for {stopped_s:.0f} seconds.\n"
    goal = ("Choose what the car should do next. A lane change is only good if that lane is clear "
            "ahead and no vehicle is close behind in it.\n")
    if variant in ("v2", "v3", "v4"):
        goal = ("The car must keep making progress along the road. If the car's lane is blocked by a "
                "stopped vehicle or obstacle and a neighbouring lane is open, change into that lane. "
                "Stay only if no neighbouring lane is open.\n")
    return (
        "You are the planner of a self-driving car. " + view + situation
        + gap_text(gaps)
        + goal
        + f"{options}\n"
        "Answer with the single letter of the best option."
    )


@dataclass
class LanePlannerConfig:
    orders: int = 2                 # option orders averaged per call
    lidar_text: bool = False        # add the LiDAR gap summary to the prompt
    extra_delay: float = 0.0        # injected latency (s) on top of the measured one
    min_latency: float = 0.0        # floor on the latency (s), e.g. to emulate a slower server
    variant: str = "v1"             # prompt wording (see prompt())
    front_only: bool = False        # show only the front camera
    reason: bool = False            # let the model think in a few sentences before the letter
    max_new_tokens: int = 160
    text_only: bool = False         # no image: same model, same text (isolates the camera's value)


class LaneVLM:
    """Qwen-VL scoring the stay/left/right letters for the lane prompt."""

    def __init__(self, model_id: str = "Qwen/Qwen3-VL-8B-Instruct", dtype: str = "bfloat16"):
        from driving.irregular.vlm import ZeroShotVLM
        self.base = ZeroShotVLM(model_id, dtype=dtype)  # loads processor, model, letter ids
        self.model_id = model_id

    def probs(self, image, text: str, n: int) -> list[float]:
        import torch

        b = self.base
        content = [{"type": "image", "image": image}, {"type": "text", "text": text}]
        chat = b.processor.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=False, add_generation_prompt=True)
        inputs = b.processor(text=[chat], images=[image], return_tensors="pt").to("cuda")
        with torch.inference_mode():
            logits = b.model(**inputs).logits[0, -1, b.letter_ids[:n]].float()
        p = logits.softmax(-1).cpu().tolist()
        if any(x != x for x in p):
            raise FloatingPointError("NaN logits")
        return p

    def generate(self, image, text: str, max_new_tokens: int) -> str:
        import torch

        b = self.base
        content = ([] if image is None else [{"type": "image", "image": image}]) + \
            [{"type": "text", "text": text}]
        chat = b.processor.apply_chat_template([{"role": "user", "content": content}],
                                               tokenize=False, add_generation_prompt=True)
        inputs = b.processor(text=[chat], images=None if image is None else [image],
                             return_tensors="pt").to("cuda")
        with torch.inference_mode():
            out = b.model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
        return b.processor.batch_decode(out[:, inputs["input_ids"].shape[1]:],
                                        skip_special_tokens=True)[0]


class LanePlanner:
    """Callable (image, lane, n_lanes, speed, gaps) -> (action, probs, seconds)."""

    def __init__(self, scorer, cfg: LanePlannerConfig):
        self.scorer, self.cfg = scorer, cfg

    def __call__(self, image, lane: int, n_lanes: int, speed_mps: float, gaps: dict | None,
                 stopped_s: float = 0.0):
        import time

        c = self.cfg
        started = time.monotonic()
        if c.text_only:
            image = None
        if c.front_only and image is not None:
            image = front_part(image)
        total: dict[str, float] = {}
        if c.reason:  # one order, free reasoning, then a final letter
            order = option_order(lane, n_lanes)
            text = prompt(lane, n_lanes, speed_mps, order, gaps if c.lidar_text else None,
                          variant=c.variant, front_only=c.front_only, stopped_s=stopped_s,
                          text_only=c.text_only)
            text = text.replace("Answer with the single letter of the best option.", REASON_SUFFIX)
            reply = self.scorer.generate(image, text, c.max_new_tokens)
            action = parse_reply(reply, order)
            self.last_reply = reply
            return action, {action: 1.0}, time.monotonic() - started
        for k in range(c.orders):
            order = option_order(lane, n_lanes, None if k == 0 else k)
            text = prompt(lane, n_lanes, speed_mps, order, gaps if c.lidar_text else None,
                          variant=c.variant, front_only=c.front_only, stopped_s=stopped_s)
            for a, p in zip(order, self.scorer.probs(image, text, len(order)), strict=True):
                total[a] = total.get(a, 0.0) + p / c.orders
        seconds = time.monotonic() - started
        return max(total, key=lambda a: total[a]), total, seconds


REASON_SUFFIX = ("First describe in one or two short sentences what is in the car's lane and in each "
                 "neighbouring lane. Then write the final line as 'Answer: X' with the letter of the "
                 "best option.")


def parse_reply(reply: str, order: list[str]) -> str:
    """Letter after the last 'Answer:'; anything unreadable counts as stay (the safe default)."""
    import re
    m = re.findall(r"Answer\s*:\s*\**\s*([A-C])", reply)
    if m and LETTERS.index(m[-1]) < len(order):
        return order[LETTERS.index(m[-1])]
    return "stay"


class RulePlanner:
    """CPU stand-in that answers with the built-in gap rule's choice (for tests and controls)."""

    def __init__(self, latency: float = 0.4):
        self.latency = latency
        self.rule_choice = 0

    def __call__(self, image, lane, n_lanes, speed_mps, gaps, stopped_s=0.0):
        action = {0: "stay", -1: "left", 1: "right"}[self.rule_choice]
        return action, {action: 1.0}, self.latency


def front_part(image):
    """Top (front-camera) part of camera_planner.capture's stacked front/rear image."""
    return image.crop((0, 0, image.width, image.height * 2 // 3))


def lane_gaps(system, d) -> dict:
    """Current/left/right (ahead, behind) LiDAR gaps from the unified system's core."""
    core = system._core
    centers = core._lane_centers_from_left(d)
    _, _, s_lane, d_right = core._lidar_to_road_points(d)
    gaps = core._lane_gaps(d, centers, s_lane, d_right)
    cur = core.target_lane_idx if core.target_lane_idx is not None else core._current_lane_idx(d, centers)
    out = {"current": gaps[cur]}
    if cur - 1 >= 0:
        out["left"] = gaps[cur - 1]
    if cur + 1 < d.n_lanes:
        out["right"] = gaps[cur + 1]
    return out


def run_lane_episode(env, seed: int, planner, cfg: LanePlannerConfig, driver_kwargs: dict,
                     render: bool = True, max_steps: int = 1000, frame_dir: str | None = None) -> dict:
    """One SafeMetaDrive episode with the unified system and an external lane planner.

    planner=None runs the built-in gap rule (router="event_lidar") in the same environment,
    which is the paired control for the VLM arm.
    """
    from metadrive.obs.state_obs import LidarStateObservation

    from driving.safemetadrive.lidar_driver import decode_observation
    from driving.safemetadrive.unified import UnifiedDrivingSystem

    env.reset(seed=seed)
    lidar = LidarStateObservation(env.config)
    obs = lidar.observe(env.agent)
    router = "event_lidar" if planner is None else "external"
    system = UnifiedDrivingSystem(obs, router=router, **driver_kwargs)
    core = system._core
    calls: list[dict] = []
    inflight: dict | None = None
    cost, steps, info = 0.0, 0, {}
    crashes: set[str] = set()
    for step in range(max_steps):
        now = step * 0.1
        if inflight is not None and now >= inflight["ready_at"]:
            req_open = core.decision_request is not None
            core.deliver_decision(DELTA[inflight["action"]])
            calls[-1]["delivered_open"] = req_open
            if DELTA[inflight["action"]]:
                calls[-1]["lane_before"] = core.target_lane_idx
            inflight = None
        if planner is not None and core.awaiting_decision and inflight is None:
            req = dict(core.decision_request)
            d = decode_observation(system.observation)
            gaps = lane_gaps(system, d)
            image = None
            if render:
                from driving.safemetadrive.camera_planner import capture as cam
                image, _ = cam(env, _NoLane())
            if isinstance(planner, RulePlanner):
                planner.rule_choice = req["rule_choice"]
            stopped_s = core.stuck_steps * 0.1
            action, probs, seconds = planner(image, req["lane"], req["n_lanes"], d.speed_mps, gaps, stopped_s)
            frame = None
            if frame_dir is not None and image is not None:
                frame = f"{seed}-{step:04d}.jpg"
                image.save(f"{frame_dir}/{frame}", quality=92)
            latency = max(cfg.min_latency, seconds) + cfg.extra_delay
            inflight = dict(action=action, ready_at=now + latency)
            calls.append(dict(t=round(now, 1), lane=req["lane"], n_lanes=req["n_lanes"],
                              action=action, probs={k: round(v, 4) for k, v in probs.items()},
                              seconds=round(seconds, 3), latency=round(latency, 3),
                              rule_choice=req["rule_choice"], front_gap=round(req["front_gap"], 1),
                              stuck=req["stuck"], speed=round(d.speed_mps, 2),
                              stopped_s=round(stopped_s, 1), frame=frame,
                              gaps={k: [round(x, 1) for x in v] for k, v in gaps.items()}))
        prev_changes = core.changes
        _, _, term, trunc, info = env.step(system.act())
        if calls and calls[-1].get("lane_before") is not None and "admitted" not in calls[-1]:
            calls[-1]["admitted"] = core.changes > prev_changes
        system.on_observation(lidar.observe(env.agent))
        steps += 1
        cost += float(info["cost"])
        for kind in ("crash_vehicle", "crash_object", "out_of_road", "crash_human"):
            if info.get(kind, False):
                crashes.add(kind)
        if term or trunc:
            break
    succ = bool(info.get("arrive_dest", False))
    return dict(
        seed=seed, success=succ, zero_cost_success=succ and cost == 0.0, cost=cost, steps=steps,
        route_completion=float(info.get("route_completion", 0.0)), violations=sorted(crashes),
        lane_changes=core.changes, reserve_steps=core.reserve_active_steps,
        planner="rule" if planner is None else type(planner).__name__, config=asdict(cfg),
        calls=calls)


class _NoLane:
    """camera_planner.capture wants a driver with a .lane; the lane planner ignores that state."""

    lane = None


def summarize(rows: list[dict]) -> dict:
    n = len(rows)
    calls = [c for r in rows for c in r["calls"]]
    agree = [c["action"] == {0: "stay", -1: "left", 1: "right"}[c["rule_choice"]] for c in calls]
    return dict(
        n=n, finished=sum(r["success"] for r in rows), zero_cost=sum(r["zero_cost_success"] for r in rows),
        any_cost=sum(r["cost"] > 0 for r in rows), calls_per_ep=len(calls) / max(n, 1),
        agree_with_rule=float(np.mean(agree)) if agree else math.nan,
        median_latency=float(np.median([c["latency"] for c in calls])) if calls else math.nan)
