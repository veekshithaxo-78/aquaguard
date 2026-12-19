"""OPTIONAL computer-vision module: a lightweight wet-surface heuristic.

Compares a *reference* photo of a dry area (pipe room, garden bed, pavement) with a
*current* photo of the same spot. Wet surfaces generally look darker, so the share of
pixels that darkened noticeably is a cheap leak indicator. It needs only Pillow + numpy.

This is a baseline: for production, fine-tune a small CNN (e.g. MobileNet) on labelled
"leak / no leak" images and swap it in behind ``detect_wet_area``.
"""
from __future__ import annotations

import numpy as np
from PIL import Image

SIZE = (256, 256)


def _gray(img) -> np.ndarray:
    if not isinstance(img, Image.Image):
        img = Image.open(img)
    return np.asarray(img.convert("L").resize(SIZE), dtype=np.int16)


def wet_area_ratio(reference, current, darken_threshold: int = 25) -> tuple[float, np.ndarray]:
    """Return (fraction of darkened pixels, boolean mask) after brightness alignment."""
    ref, cur = _gray(reference), _gray(current)
    cur = cur + int(np.median(ref) - np.median(cur))  # cancel global lighting change
    mask = (ref - cur) > darken_threshold
    return float(mask.mean()), mask


def detect_wet_area(reference, current, alarm_ratio: float = 0.03) -> dict:
    ratio, mask = wet_area_ratio(reference, current)
    return {"wet_ratio": ratio, "leak_suspected": ratio > alarm_ratio, "mask": mask}
