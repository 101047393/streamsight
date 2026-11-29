"""Layer 2: things that stay the same thing over time.

Two kinds of track, after SAM 2's idea that an object is found once and then carried forward by
a memory of what it looked like, not found again in every frame:

- MotionTracks: whatever moves gets an id, from the gate's regions, matched by overlap.
- TargetTracker: something Claude names in words ("the player in red"), found once by CLIP among
  proposals, then followed by matching its remembered appearance near where it was last.
  (The appearance memory is a template here; a SAM 2 backend can take its place behind `follow`.)
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

from .gate import Box, crop, iou


@dataclass
class Track:
    id: int
    label: str
    box: Box
    first_t: float
    last_t: float
    hits: int = 1
    misses: int = 0
    path: list[tuple[float, Box]] = field(default_factory=list)
    lost: bool = False

    def summary(self) -> dict:
        p = self.path
        step = max(1, len(p) // 12)
        return {"id": self.id, "label": self.label, "first_t": round(self.first_t, 2), "last_t": round(self.last_t, 2),
                "box": list(self.box), "lost": self.lost,
                "path": [[round(t, 2), *b] for t, b in p[::step]] + ([[round(p[-1][0], 2), *p[-1][1]]] if p else [])}


class MotionTracks:
    def __init__(self, max_misses: int = 4, min_hits: int = 2):
        self.tracks: dict[int, Track] = {}
        self.next_id = 1
        self.max_misses, self.min_hits = max_misses, min_hits

    def step(self, t: float, regions: list[Box]) -> tuple[list[Track], list[Track]]:
        """Returns (tracks confirmed this step, tracks ended this step)."""
        live = [tr for tr in self.tracks.values() if not tr.lost]
        used: set[int] = set()
        for tr in live:
            best, bi = 0.15, -1
            for i, r in enumerate(regions):
                if i not in used and (o := iou(tr.box, r)) > best:
                    best, bi = o, i
            if bi >= 0:
                used.add(bi)
                tr.box, tr.last_t, tr.hits, tr.misses = regions[bi], t, tr.hits + 1, 0
                tr.path.append((t, regions[bi]))
            else:
                tr.misses += 1
        born, ended = [], []
        for i, r in enumerate(regions):
            if i not in used:
                tr = Track(self.next_id, "moving", r, t, t, path=[(t, r)])
                self.tracks[tr.id] = tr
                self.next_id += 1
        for tr in list(self.tracks.values()):
            if tr.lost:
                continue
            if tr.hits == self.min_hits and tr.misses == 0:
                born.append(tr)
            if tr.misses > self.max_misses:
                tr.lost = True
                if tr.hits >= self.min_hits:
                    ended.append(tr)
                else:
                    del self.tracks[tr.id]
        return born, ended


class TargetTracker:
    def __init__(self, track: Track, rgb: np.ndarray, min_score: float = 0.5):
        self.track = track
        self.min_score = min_score
        track.box = tighten(rgb, track.box)
        if not track.path or track.path[-1][1] != track.box:
            track.path.append((track.last_t, track.box))
        self.template = crop(rgb, track.box).astype(np.float32)

    def follow(self, t: float, rgb: np.ndarray) -> bool:
        if self.track.lost:
            return False
        x, y, w, h = self.track.box
        H, W = rgb.shape[:2]
        pad = max(w, h)
        x0, y0, x1, y1 = max(0, x - pad), max(0, y - pad), min(W, x + w + pad), min(H, y + h + pad)
        win = rgb[y0:y1, x0:x1].astype(np.float32)
        th, tw = self.template.shape[:2]
        if win.shape[0] < th or win.shape[1] < tw:
            return self._miss()
        res = cv2.matchTemplate(win, self.template, cv2.TM_CCOEFF_NORMED)
        _, score, _, loc = cv2.minMaxLoc(res)
        if score < self.min_score:
            return self._miss()
        box = (x0 + loc[0], y0 + loc[1], tw, th)
        tr = self.track
        tr.box, tr.last_t, tr.hits, tr.misses = box, t, tr.hits + 1, 0
        tr.path.append((t, box))
        # Appearance memory drifts slowly with the object.
        new = rgb[box[1]:box[1] + th, box[0]:box[0] + tw].astype(np.float32)
        if new.shape == self.template.shape:
            self.template = cv2.addWeighted(self.template, 0.85, new, 0.15, 0)
        return True

    def _miss(self) -> bool:
        self.track.misses += 1
        if self.track.misses > 6:
            self.track.lost = True
        return False


def tighten(rgb: np.ndarray, box: Box, min_part: float = 0.04) -> Box:
    """Shrink a loose box to the thing in it: what differs from the colour of the box's own edge."""
    x, y, w, h = box
    c = crop(rgb, box).astype(np.int16)
    if c.shape[0] < 6 or c.shape[1] < 6:
        return box
    edge = np.concatenate([c[0], c[-1], c[:, 0], c[:, -1]])
    bg = np.median(edge, 0)
    fg = (np.abs(c - bg).max(2) > 40).astype(np.uint8)
    fg = cv2.morphologyEx(fg, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, _, st, _ = cv2.connectedComponentsWithStats(fg, connectivity=8)
    if n < 2:
        return box
    i = 1 + int(st[1:, 4].argmax())
    bx, by, bw, bh, a = st[i]
    if a < min_part * w * h:
        return box
    return (x + int(bx), y + int(by), int(bw), int(bh))


def proposals(shape, regions: list[Box]) -> list[Box]:
    """Where an object named in words may be: the moving regions and windows at three scales."""
    H, W = shape[:2]
    out = list(regions)
    for frac in (0.5, 0.33, 0.2):
        w, h = int(W * frac), int(H * frac)
        for y in np.linspace(0, H - h, max(2, round(1 / frac) + 1)).astype(int):
            for x in np.linspace(0, W - w, max(2, round(1 / frac) + 1)).astype(int):
                out.append((int(x), int(y), w, h))
    return out
