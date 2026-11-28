"""Cheap camera answerers for the object planner (comparison rows for the VLM).

Same interface as driving.irregular.escalation.VLMCaller, so the trigger, crops, hold re-checks
and actions are identical; only the model answering the question differs.
    __call__(image, state, crop, truth) -> (action, seconds)
    verify_hold(image, state, crop, truth) -> (P(keep waiting), seconds)

The descriptions and their actions were fixed before any final run and are not tuned on test maps.
"""

from __future__ import annotations

import time

# (description, action). The action is what the object planner does for that kind of object.
CLIP_LABELS = (
    ("a road worker holding a red STOP sign", "stop"),
    ("a road worker holding a SLOW sign", "careful"),
    ("a pedestrian standing in the middle of the road", "stop"),
    ("a road closed barrier blocking the road", "careful"),
    ("a lane closed sign at the roadside", "careful"),
    ("a billboard at the side of the road", "continue"),
    ("a person standing at the side of the road", "continue"),
    ("traffic cones on the road", "continue"),
    ("a car on the road", "continue"),
    ("an empty road", "continue"),
)
CLIP_MODEL = "openai/clip-vit-large-patch14"


class ClipAnswerer:
    """CLIP zero-shot: score the crop (or the image) against fixed descriptions."""

    def __init__(self, model_id: str = CLIP_MODEL, device: str = "cuda"):
        import torch
        from transformers import CLIPModel, CLIPProcessor

        self.device = device if torch.cuda.is_available() else "cpu"
        self.model = CLIPModel.from_pretrained(model_id).to(self.device).eval()
        self.processor = CLIPProcessor.from_pretrained(model_id)
        self.texts = [d for d, _ in CLIP_LABELS]
        self.actions = [a for _, a in CLIP_LABELS]

    def scores(self, image) -> list[float]:
        import torch
        inputs = self.processor(text=self.texts, images=image, return_tensors="pt", padding=True)
        inputs = {k: v.to(self.device) for k, v in inputs.items()}
        with torch.inference_mode():
            return self.model(**inputs).logits_per_image[0].softmax(-1).float().cpu().tolist()

    def action_probs(self, image) -> dict[str, float]:
        probs: dict[str, float] = {}
        for action, p in zip(self.actions, self.scores(image), strict=True):
            probs[action] = probs.get(action, 0.0) + p
        return probs

    def __call__(self, image, state, crop, truth):
        started = time.monotonic()
        probs = self.action_probs(crop if crop is not None else image)
        return max(probs, key=probs.get), time.monotonic() - started

    def verify_hold(self, image, state, crop, truth):
        started = time.monotonic()
        return self.action_probs(crop if crop is not None else image).get("stop", 0.0), \
            time.monotonic() - started


def ocr_action(text: str) -> str:
    """STOP -> stop, SLOW -> careful, anything else -> continue."""
    t = text.upper()
    if "STOP" in t:
        return "stop"
    if "SLOW" in t:
        return "careful"
    return "continue"


class OcrAnswerer:
    """Read text in the crop with Tesseract; act only on the words STOP and SLOW."""

    def __init__(self):
        import pytesseract  # needs the tesseract binary (installed in the Modal image)
        self.tess = pytesseract

    def read(self, image) -> str:
        from PIL import ImageOps
        gray = ImageOps.grayscale(image)
        big = gray.resize((gray.width * 3, gray.height * 3))  # small crops: upscale before reading
        return self.tess.image_to_string(big, config="--psm 6") + " " + \
            self.tess.image_to_string(ImageOps.invert(big), config="--psm 6")

    def __call__(self, image, state, crop, truth):
        started = time.monotonic()
        return ocr_action(self.read(crop if crop is not None else image)), time.monotonic() - started

    def verify_hold(self, image, state, crop, truth):
        started = time.monotonic()
        keep = 1.0 if ocr_action(self.read(crop if crop is not None else image)) == "stop" else 0.0
        return keep, time.monotonic() - started
