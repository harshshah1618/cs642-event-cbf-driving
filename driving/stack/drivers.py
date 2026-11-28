"""Layer 2: the driver. Steering and throttle toward the target lane at the requested speed.

Two interchangeable drivers with the same inputs:
  * PPODriver: a 64x64 network (12 sensor features), trained with PPO inside the safety filter;
  * HandWrittenDriver: a lane-following controller (also the teacher the PPO driver first copied).

A driver never decides lanes and never overrides the safety filter: the system applies the filter
to whatever the driver proposes.
"""

from __future__ import annotations

import math

import numpy as np

from driving.stack.safety_filter import speed_to_throttle


class HandWrittenDriver:
    kind = "hand-written"

    def __init__(self):
        self.prev_steer = 0.0  # last steering after the filter (rate limit reference)

    def steer(self, d, target_offset_m: float) -> float:
        """Rate-limited steering toward the target lane centre (before the filter's edge guard)."""
        k_lat = 0.36 * (1.0 / (1.0 + 0.05 * d.speed_mps))
        ff = 0.0
        if math.isfinite(d.bend1_radius_m) and d.bend1_radius_m > 5.0:
            ff = float(np.clip(-d.bend1_dir * (0.9 / d.bend1_radius_m), -0.12, 0.12))
        bias = 0.0  # keep clear of the curb on tight bends
        if math.isfinite(d.bend1_radius_m) and d.bend1_radius_m < 25.0:
            if d.dist_right < 2.2:
                bias = -0.35
            elif d.dist_left < 2.2:
                bias = +0.35
        raw = 1.45 * d.heading_err - k_lat * np.clip(target_offset_m + bias, -4.0, 4.0) + ff
        max_d = 0.32 if d.speed_mps > 6.0 else 0.45
        return float(np.clip(raw, self.prev_steer - max_d, self.prev_steer + max_d))

    def commit(self, steer_after_filter: float) -> None:
        self.prev_steer = steer_after_filter

    @staticmethod
    def throttle(d, target_speed: float) -> float:
        return speed_to_throttle(target_speed, d.speed_mps)


def load_sb3_actor(zip_path: str):
    """Deterministic actor MLP from an SB3 .zip checkpoint, in plain PyTorch."""
    import io
    import zipfile

    import torch

    torch.set_num_threads(1)
    with zipfile.ZipFile(zip_path) as zf:
        sd = torch.load(io.BytesIO(zf.read("policy.pth")), map_location="cpu", weights_only=True)
    w0, b0 = sd["mlp_extractor.policy_net.0.weight"], sd["mlp_extractor.policy_net.0.bias"]
    w1, b1 = sd["mlp_extractor.policy_net.2.weight"], sd["mlp_extractor.policy_net.2.bias"]
    w2, b2 = sd["action_net.weight"], sd["action_net.bias"]
    net = torch.nn.Sequential(
        torch.nn.Linear(w0.shape[1], w0.shape[0]), torch.nn.Tanh(),
        torch.nn.Linear(w1.shape[1], w1.shape[0]), torch.nn.Tanh(),
        torch.nn.Linear(w2.shape[1], w2.shape[0]),
    )
    for layer, (w, b) in zip((net[0], net[2], net[4]), ((w0, b0), (w1, b1), (w2, b2)), strict=True):
        layer.weight.data.copy_(w)
        layer.bias.data.copy_(b)
    net.eval()

    def predict(feats: np.ndarray) -> np.ndarray:
        with torch.inference_mode():
            return net(torch.as_tensor(feats, dtype=torch.float32)).numpy()

    predict.input_dim = int(w0.shape[1])  # type: ignore[attr-defined]
    return predict


class PPODriver:
    kind = "ppo"

    def __init__(self, checkpoint: str):
        self.net = load_sb3_actor(checkpoint)
        if getattr(self.net, "input_dim", 0) != 12:
            raise ValueError(f"{checkpoint}: expected the 12-feature driver, got {self.net.input_dim}")

    @staticmethod
    def features(d, target_offset_m: float, target_speed: float, prev_steer: float) -> np.ndarray:
        look = max(3.0, 0.6 * d.speed_mps)
        alpha = math.atan2(-target_offset_m, look) + d.heading_err
        alpha = math.atan2(math.sin(alpha), math.cos(alpha))
        k1 = (d.bend1_dir / d.bend1_radius_m) if math.isfinite(d.bend1_radius_m) else 0.0
        k2 = (d.bend2_dir / d.bend2_radius_m) if math.isfinite(d.bend2_radius_m) else 0.0
        return np.array([alpha, d.speed_mps / 15.0, target_speed / 15.0, -target_offset_m / 5.0,
                         d.heading_err, k1 * 10.0, k2 * 10.0, d.dist_left / 10.0, d.dist_right / 10.0,
                         d.ckpt1_fwd / 30.0, d.ckpt1_left / 15.0, prev_steer], dtype=np.float32)

    def act(self, d, target_offset_m: float, target_speed: float, prev_steer: float) -> tuple[float, float]:
        out = self.net(self.features(d, target_offset_m, target_speed, prev_steer))
        return float(np.clip(out[0], -1.0, 1.0)), float(np.clip(out[1], -1.0, 1.0))
