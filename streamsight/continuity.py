"""Where a continuous motion stops being continuous.

No model and no training: only the assumption that things do not jump. With dense optical flow
between consecutive frames (at the film's own rate, or close to it):

- jerk: the motion between t and t+1 does not follow from the motion between t-1 and t (a pose pop,
  a weapon jumping, cloth snapping). Measured where things move, against how fast they move there.
- appearance: frame t+1 is not frame t moved by its own motion (going black, a flicker, something
  appearing from nowhere). The part of the change the motion cannot explain.

Each is compared with the same film's own usual level (median and spread over the film), so a fast
swing is not odd for being fast. The result is a ranked list of short moments, each with a box: where
to look, for Claude to judge. It cannot see what is wrong but smooth (stiff cloth, no weight).
"""
from __future__ import annotations

from dataclasses import dataclass

import cv2
import numpy as np

from .gate import Box
from .sources import frames as read_frames


@dataclass
class Odd:
    t: float  # the frame where it happens (the later of the pair)
    kind: str  # "jerk" or "appearance"
    score: float  # how many spreads above the film's usual level
    box: Box  # where, in the video's pixels

    def info(self) -> dict:
        return {"t": round(self.t, 3), "kind": self.kind, "score": round(self.score, 1), "box": list(self.box)}


def _flow(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0)


def _box_of(mask: np.ndarray, scale: float, shape) -> Box:
    ys, xs = np.nonzero(mask)
    H, W = shape
    if len(xs) == 0:
        return (0, 0, int(W * scale), int(H * scale))
    x0, x1 = np.percentile(xs, [2, 98])
    y0, y1 = np.percentile(ys, [2, 98])
    pad = 6
    x0, y0 = max(0, x0 - pad), max(0, y0 - pad)
    x1, y1 = min(W, x1 + pad), min(H, y1 + pad)
    return (int(x0 * scale), int(y0 * scale), int((x1 - x0) * scale), int((y1 - y0) * scale))


def analyse(source: str, fps: float = 30.0, width: int = 320, region: Box | None = None,
            start: float | None = None, end: float | None = None) -> dict:
    """Score every frame of `source` (or of `region` of it) for jerk and appearance breaks."""
    grey, times, full_w, offset = [], [], None, (0, 0)
    for t, rgb in read_frames(source, fps=fps, start=start or 0.0):
        if end is not None and t > end:
            break
        if full_w is None:
            full_w = rgb.shape[1]
        if region is not None:
            x, y, w, h = region
            rgb = rgb[y:y + h, x:x + w]
            offset = (x, y)
        s = width / rgb.shape[1]
        g = cv2.cvtColor(cv2.resize(rgb, (width, max(8, round(rgb.shape[0] * s))), interpolation=cv2.INTER_AREA),
                         cv2.COLOR_RGB2GRAY)
        grey.append(cv2.GaussianBlur(g, (3, 3), 0))
        times.append(t)
    if len(grey) < 4:
        return {"times": times, "jerk": [], "appearance": [], "odd": []}
    scale = (region[2] if region else full_w) / width
    flows = [_flow(grey[i], grey[i + 1]) for i in range(len(grey) - 1)]
    H, W = grey[0].shape
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)

    jerk = np.zeros(len(grey))
    appear = np.zeros(len(grey))
    where_j, where_a = [None] * len(grey), [None] * len(grey)
    for i in range(1, len(flows)):
        f0, f1 = flows[i - 1], flows[i]
        speed = np.maximum(np.linalg.norm(f0, axis=2), np.linalg.norm(f1, axis=2))
        moving = speed > 0.5
        if moving.mean() > 0.002:
            # Compare the new motion with the old motion carried to where things now are.
            carried = cv2.remap(f0, xx - f0[..., 0], yy - f0[..., 1], cv2.INTER_LINEAR)
            d = np.linalg.norm(f1 - carried, axis=2)
            rel = d / (speed + 1.0)
            v = rel[moving]
            jerk[i + 1] = float(np.percentile(v, 95))
            where_j[i + 1] = moving & (rel > np.percentile(v, 90))
        # The change from i to i+1 that i's own motion (i -> i+1) cannot explain.
        warped = cv2.remap(grey[i], xx - f1[..., 0], yy - f1[..., 1], cv2.INTER_LINEAR)
        res = cv2.absdiff(grey[i + 1], warped).astype(np.float32)
        appear[i + 1] = float(np.percentile(res, 99.5))
        where_a[i + 1] = res > max(25.0, np.percentile(res, 99.5) * 0.6)

    def z(x, floor):
        """Spreads above the film's usual level. The spread has a floor: in a film that barely moves,
        a tiny spread would make any small change look enormous."""
        x = np.asarray(x)
        core = x[x > 0]
        if len(core) < 3:
            return np.zeros_like(x)
        med = np.median(core)
        mad = max(np.median(np.abs(core - med)) * 1.4826, 0.15 * med, floor)
        return np.where(x > 0, (x - med) / mad, 0.0)

    zj, za = z(jerk, 0.05), z(appear, 3.0)  # jerk is relative to speed; appearance is in grey levels
    odd: list[Odd] = []
    for kind, zz, where in (("jerk", zj, where_j), ("appearance", za, where_a)):
        for i in range(1, len(zz) - 1):
            if zz[i] >= 4.0 and zz[i] >= zz[i - 1] and zz[i] >= zz[i + 1] and where[i] is not None:
                b = _box_of(where[i], scale, (H, W))
                odd.append(Odd(times[i], kind, float(zz[i]), (b[0] + offset[0], b[1] + offset[1], b[2], b[3])))
    odd.sort(key=lambda o: -o.score)
    # One moment per tenth of a second: a pop shows on a frame or two, not as a dozen entries.
    kept: list[Odd] = []
    for o in odd:
        if all(abs(o.t - k.t) > 0.1 for k in kept):
            kept.append(o)
    return {"fps": fps, "times": times, "jerk": zj.round(1).tolist(), "appearance": za.round(1).tolist(),
            "odd": [o.info() for o in kept[:12]]}


def strip(source: str, t: float, box: Box | None, n: int = 6, fps: float = 30.0, tile: int = 260) -> np.ndarray | None:
    """n consecutive frames around t (at `fps`), cropped to box (grown to show context), side by side."""
    half = n // 2
    t0 = max(0.0, t - half / fps)
    got = []
    for tt, rgb in read_frames(source, fps=fps, start=t0):
        got.append((tt, rgb))
        if len(got) >= n:
            break
    if not got:
        return None
    H, W = got[0][1].shape[:2]
    if box is not None:
        x, y, w, h = box
        side = int(max(w, h, H * 0.25) * 1.6)
        cx, cy = x + w // 2, y + h // 2
        x0 = int(min(max(0, cx - side // 2), max(0, W - side)))
        y0 = int(min(max(0, cy - side // 2), max(0, H - side)))
        side = min(side, W - x0, H - y0)
        crop = (x0, y0, side, side)
    else:
        crop = (0, 0, W, H)
    tiles = []
    for tt, rgb in got:
        x, y, w, h = crop
        c = cv2.resize(rgb[y:y + h, x:x + w], (tile, round(tile * h / w)), interpolation=cv2.INTER_AREA).copy()
        label = f"{tt:.3f}s"
        cv2.putText(c, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(c, label, (5, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
        tiles.append(c)
    return np.hstack(tiles)


class Online:
    """The same two measures, frame by frame as a live source plays, against the recent usual level
    (the last `window` frames) instead of the whole film's. An odd frame is reported one frame late:
    only the next frame shows whether it was a peak."""

    def __init__(self, width: int = 320, window: int = 300, warmup: int = 20, threshold: float = 4.0):
        from collections import deque
        self.width, self.warmup, self.threshold = width, warmup, threshold
        self.grey: list[np.ndarray] = []
        self.flow: np.ndarray | None = None
        self.hist = {"jerk": deque(maxlen=window), "appearance": deque(maxlen=window)}
        self.pending: dict[str, tuple[float, float, np.ndarray] | None] = {"jerk": None, "appearance": None}
        self.scale = 1.0
        self.grid = None

    def _z(self, kind: str, v: float, floor: float) -> float:
        h = [x for x in self.hist[kind] if x > 0]
        if len(h) < self.warmup:
            return 0.0
        med = float(np.median(h))
        mad = max(float(np.median(np.abs(np.array(h) - med))) * 1.4826, 0.15 * med, floor)
        return (v - med) / mad

    def step(self, t: float, rgb: np.ndarray) -> list[Odd]:
        s = self.width / rgb.shape[1]
        self.scale = 1 / s
        g = cv2.GaussianBlur(cv2.cvtColor(cv2.resize(rgb, (self.width, max(8, round(rgb.shape[0] * s))),
                                                     interpolation=cv2.INTER_AREA), cv2.COLOR_RGB2GRAY), (3, 3), 0)
        self.grey = (self.grey + [g])[-2:]
        if len(self.grey) < 2 or self.grey[0].shape != g.shape:
            return []
        H, W = g.shape
        if self.grid is None or self.grid[0].shape != g.shape:
            yy, xx = np.mgrid[0:H, 0:W].astype(np.float32)
            self.grid = (yy, xx)
        yy, xx = self.grid
        f1 = _flow(self.grey[0], g)
        values: dict[str, tuple[float, np.ndarray | None]] = {}
        warped = cv2.remap(self.grey[0], xx - f1[..., 0], yy - f1[..., 1], cv2.INTER_LINEAR)
        res = cv2.absdiff(g, warped).astype(np.float32)
        a = float(np.percentile(res, 99.5))
        values["appearance"] = (a, res > max(25.0, a * 0.6))
        if self.flow is not None:
            f0 = self.flow
            speed = np.maximum(np.linalg.norm(f0, axis=2), np.linalg.norm(f1, axis=2))
            moving = speed > 0.5
            if moving.mean() > 0.002:
                carried = cv2.remap(f0, xx - f0[..., 0], yy - f0[..., 1], cv2.INTER_LINEAR)
                rel = np.linalg.norm(f1 - carried, axis=2) / (speed + 1.0)
                v = rel[moving]
                j = float(np.percentile(v, 95))
                values["jerk"] = (j, moving & (rel > np.percentile(v, 90)))
        self.flow = f1
        out = []
        for kind, floor in (("jerk", 0.05), ("appearance", 3.0)):
            if kind not in values:
                continue
            v, where = values[kind]
            z = self._z(kind, v, floor)
            self.hist[kind].append(v if z < self.threshold else float(np.median(self.hist[kind] or [v])))
            prev = self.pending[kind]
            if prev is not None and z < prev[1]:  # the previous frame was a peak above the threshold
                out.append(Odd(prev[0], kind, prev[1], _box_of(prev[2], self.scale, (H, W))))
                self.pending[kind] = None
            if z >= self.threshold and (self.pending[kind] is None or z >= self.pending[kind][1]):
                self.pending[kind] = (t, z, where)
        return out
