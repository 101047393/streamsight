"""Judgements that need no understanding: what the pixels of a region did.

A region is named by
  "x,y,w,h"              a box in the video's pixels
  "text:Save"            the box round the words "Save" read off the frame (OCR), grown to its control
  "css:#save"            (web pages) the element's own box, from the page
  "center", "top", "bottom", "left", "right", "whole"
and tested for
  greyed      colour and contrast fell, against how the region looked at `since` (or, with no earlier
              look, it is grey now): a disabled button
  content     it holds something: edges and contrast (a chart drawn, an image loaded, text shown)
  blank       it holds nothing: one flat colour
  moving      it changes from frame to frame (a spinner, an animation); still: it does not
  stopped     it moved at some time since `since`, and is still now (a spinner that has finished)
  changed     it differs from how it looked at `since`; unchanged: it does not
  like        it matches a reference picture (a file), as a whole
  overlay     the rest of the frame darkened round it (a modal dialog over a dimmed page)
Every answer carries the numbers it was decided on.
"""
from __future__ import annotations

import cv2
import numpy as np

TESTS = ("greyed", "content", "blank", "moving", "still", "stopped", "changed", "unchanged", "like", "overlay")


def inner(rgb: np.ndarray, frac: float = 0.08, least: int = 3) -> np.ndarray:
    """The region less its edges: a box's own border or frame is not what it holds."""
    h, w = rgb.shape[:2]
    my, mx = max(least, int(h * frac)), max(least, int(w * frac))
    if h <= 2 * my or w <= 2 * mx:
        return rgb
    return rgb[my:h - my, mx:w - mx]


def measure(rgb: np.ndarray) -> dict:
    """The few numbers every test is made of, for one crop."""
    if rgb.size == 0:
        return {"saturation": 0.0, "contrast": 0.0, "edges": 0.0, "brightness": 0.0}
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    grey = cv2.cvtColor(rgb, cv2.COLOR_RGB2GRAY)
    edges = cv2.Canny(grey, 60, 160)
    return {"saturation": round(float(hsv[..., 1].mean()) / 255, 3),
            "contrast": round(float(grey.std()) / 255, 3),
            "edges": round(float((edges > 0).mean()), 4),
            "brightness": round(float(grey.mean()) / 255, 3)}


def crop(rgb: np.ndarray, box) -> np.ndarray:
    x, y, w, h = (int(v) for v in box)
    H, W = rgb.shape[:2]
    x0, y0 = max(0, x), max(0, y)
    return rgb[y0:min(H, y + h), x0:min(W, x + w)]


def named_box(name: str, shape) -> tuple[int, int, int, int] | None:
    H, W = shape[:2]
    boxes = {"whole": (0, 0, W, H), "center": (W // 4, H // 4, W // 2, H // 2),
             "top": (0, 0, W, H // 4), "bottom": (0, 3 * H // 4, W, H // 4),
             "left": (0, 0, W // 4, H), "right": (3 * W // 4, 0, W // 4, H)}
    if name in boxes:
        return boxes[name]
    try:
        x, y, w, h = (int(float(v)) for v in name.split(","))
        return (x, y, w, h)
    except ValueError:
        return None


def grow_to_control(rgb: np.ndarray, box) -> tuple[int, int, int, int]:
    """From the box round some words to the control they are probably on (a button's face): the words'
    box widened by a margin in proportion to their height."""
    x, y, w, h = box
    H, W = rgb.shape[:2]
    pad_x, pad_y = int(h * 1.2), int(h * 0.6)
    x0, y0 = max(0, x - pad_x), max(0, y - pad_y)
    x1, y1 = min(W, x + w + pad_x), min(H, y + h + pad_y)
    return (x0, y0, x1 - x0, y1 - y0)


def judge(test: str, now: np.ndarray, before: np.ndarray | None = None, frames: list[np.ndarray] | None = None,
          reference: np.ndarray | None = None, full_now: np.ndarray | None = None,
          full_before: np.ndarray | None = None, box=None) -> dict:
    """True / False for `test` on the region, with the numbers it was decided on."""
    m = measure(now)
    out = {"now": m}
    if before is not None:
        out["before"] = measure(before)
    if test in ("content", "blank"):
        mi = measure(inner(now))  # what the box holds, not its border
        out["inside"] = mi
        holds = (mi["edges"] > 0.02 or mi["contrast"] > 0.08) if test == "content" else \
            (mi["edges"] <= 0.005 and mi["contrast"] <= 0.03)
    elif test == "greyed":
        if before is not None:
            b = out["before"]
            fell = (m["saturation"] < 0.5 * b["saturation"] and b["saturation"] > 0.1) or \
                   (m["contrast"] < 0.6 * b["contrast"] and b["contrast"] > 0.05)
            holds = bool(fell and m["saturation"] < 0.25)
        else:
            holds = m["saturation"] < 0.12 and m["contrast"] < 0.25
    elif test in ("moving", "still", "stopped"):
        def motion(fs):
            seq = [cv2.cvtColor(f, cv2.COLOR_RGB2GRAY).astype(np.int16) for f in (fs or []) if f.size]
            seq = [f for f in seq if f.shape == seq[0].shape] if seq else []
            return [float(np.abs(a - b).mean()) for a, b in zip(seq, seq[1:])]
        recent = motion((frames or [])[-4:])  # the last few frames: is it moving now?
        out["frame_to_frame_now"] = round(max(recent), 2) if recent else None
        moving_now = bool(recent) and max(recent) > 1.5
        if test == "moving":
            holds = moving_now
        elif test == "still":
            holds = bool(recent) and not moving_now
        else:  # stopped: it moved earlier in the span, and does not now
            earlier = motion(frames or [])
            out["frame_to_frame_most"] = round(max(earlier), 2) if earlier else None
            holds = bool(recent) and not moving_now and bool(earlier) and max(earlier) > 1.5
    elif test in ("changed", "unchanged"):
        if before is None or before.shape != now.shape:
            return {**out, "holds": "unclear", "why": "no earlier look at this region to compare with"}
        d = float(np.abs(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY).astype(np.int16)
                         - cv2.cvtColor(before, cv2.COLOR_RGB2GRAY).astype(np.int16)).mean())
        out["difference"] = round(d, 2)
        holds = d > 4.0 if test == "changed" else d <= 4.0
    elif test == "like":
        if reference is None:
            return {**out, "holds": "unclear", "why": "no reference picture"}
        a = cv2.resize(cv2.cvtColor(now, cv2.COLOR_RGB2GRAY), (128, 128)).astype(np.float32)
        r = cv2.resize(cv2.cvtColor(reference, cv2.COLOR_RGB2GRAY), (128, 128)).astype(np.float32)
        a, r = a - a.mean(), r - r.mean()
        sim = float((a * r).sum() / (np.sqrt((a * a).sum() * (r * r).sum()) + 1e-6))
        out["similarity"] = round(sim, 3)
        holds = sim >= 0.9
    elif test == "overlay":
        if full_before is None or full_now is None or box is None:
            return {**out, "holds": "unclear", "why": "needs the whole frame before and now"}
        mask = np.ones(full_now.shape[:2], bool)
        x, y, w, h = box
        mask[max(0, y):y + h, max(0, x):x + w] = False
        bn = float(cv2.cvtColor(full_now, cv2.COLOR_RGB2GRAY)[mask].mean())
        bb = float(cv2.cvtColor(full_before, cv2.COLOR_RGB2GRAY)[mask].mean())
        out["outside_brightness"] = {"before": round(bb / 255, 3), "now": round(bn / 255, 3)}
        holds = bn < 0.8 * bb
    else:
        return {**out, "holds": "unclear", "why": f"unknown test {test!r}: one of {', '.join(TESTS)}"}
    return {**out, "holds": bool(holds)}
