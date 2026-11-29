"""Which moments of a video Claude should see, and the video's rhythm as text.

Every analysed frame is recorded: how much of it moved, where, and a small picture. Then:
- pick(k): the frames worth a look: the peaks of motion (the fastest moments: a swing's hit, a
  cloak at its widest), the jumps (motion that starts, stops or changes suddenly: pops, snaps),
  and evenly spaced frames so that nothing long goes unseen.
- profile(): motion over time as one line of digits, for reading rhythm without any picture.
Bounded: past `max_frames`, every other unpicked picture is dropped, so coverage stays even.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np

from .gate import Box
from .memory import decode_jpeg, encode_jpeg


@dataclass
class Moment:
    t: float
    motion: float  # fraction of the frame moving since the previous analysed frame
    change: float  # fraction of tiles changed since last encoded
    boxes: list[Box] = field(default_factory=list)
    jpeg: bytes | None = None
    mask: np.ndarray | None = None  # where it moved, MASK_W wide


MASK_W = 64
PAN = 0.5  # more of the frame than this moving at once: the camera moved, not a subject


class Moments:
    def __init__(self, width: int = 480, max_frames: int = 900):
        self.width, self.max_frames = width, max_frames
        self.items: list[Moment] = []
        self.size: tuple[int, int] | None = None  # the video's own (w, h)
        self.lock = threading.Lock()
        self.last_sheet: list[tuple[float, Box | None]] = []

    def add(self, t: float, rgb: np.ndarray, motion: float, change: float, boxes: list[Box], mask=None):
        with self.lock:
            self.size = (rgb.shape[1], rgb.shape[0])
            small = None
            if mask is not None:
                h = max(1, round(mask.shape[0] * MASK_W / mask.shape[1]))
                small = cv2.resize(mask.astype(np.float32), (MASK_W, h), interpolation=cv2.INTER_AREA)
            self.items.append(Moment(t, motion, change, list(boxes), encode_jpeg(rgb, self.width, 80), small))
            pictured = [m for m in self.items if m.jpeg]
            if len(pictured) > self.max_frames:
                for m in pictured[1:-1:2]:
                    m.jpeg = None

    # -- choosing --------------------------------------------------------------------------
    def pick(self, k: int = 12, start: float | None = None, end: float | None = None) -> list[tuple[Moment, str]]:
        with self.lock:
            ms = [m for m in self.items if m.jpeg and (start is None or m.t >= start) and (end is None or m.t <= end)]
        if len(ms) <= k:
            return [(m, "all") for m in ms]
        t0, t1 = ms[0].t, ms[-1].t
        gap = (t1 - t0) / (k * 1.5)  # picks closer than this say the same thing
        mot = np.array([m.motion for m in ms])
        jump = np.abs(np.diff(mot, prepend=mot[0]))
        chosen: dict[int, str] = {}

        def take(order, n, why):
            for i in order:
                if n <= 0:
                    break
                if i in chosen or any(abs(ms[i].t - ms[j].t) < gap for j in chosen):
                    continue
                chosen[i] = why
                n -= 1

        # Peaks first (a peak is a local maximum), then the sharpest jumps, then even cover.
        peaks = [i for i in range(len(ms)) if mot[i] > 0 and mot[i] >= mot[max(0, i - 1)] and mot[i] >= mot[min(len(ms) - 1, i + 1)]]
        take(sorted(peaks, key=lambda i: -mot[i]), k // 2, "peak")
        if jump.max() > 0:
            take([i for i in np.argsort(-jump) if jump[i] > 0.25 * jump.max()], k // 4, "jump")
        take([0, len(ms) - 1], 2, "even")
        while len(chosen) < k:  # fill the widest hole in time
            ts = sorted([ms[j].t for j in chosen] + [t0, t1])
            a, b = max(zip(ts, ts[1:]), key=lambda p: p[1] - p[0])
            mid = (a + b) / 2
            i = min(range(len(ms)), key=lambda i: abs(ms[i].t - mid))
            if i in chosen:
                break
            chosen[i] = "even"
        return sorted(((ms[i], why) for i, why in chosen.items()), key=lambda p: p[0].t)

    # -- the subject -------------------------------------------------------------------------
    def subject(self, start=None, end=None, pad: float = 0.35, min_h: float = 0.3, max_area: float = 0.6) -> Box | None:
        """The part of the frame where the action is: where motion gathered over [start, end], padded,
        in the video's shape and pixels. None when it is most of the frame (a moving camera, a wide scene)."""
        with self.lock:
            ms = [m for m in self.items if m.mask is not None and m.motion < PAN
                  and (start is None or m.t >= start) and (end is None or m.t <= end)]
        if not ms or not self.size:
            return None

        def spread(mask):  # how much of the frame's area the motion's own bounding box covers
            ys, xs = np.nonzero(mask > 0.05)
            if len(xs) == 0:
                return 0.0
            return (xs.max() - xs.min() + 1) * (ys.max() - ys.min() + 1) / mask.size

        # A moving camera moves everything at once: such frames say nothing of where the subject is.
        local = [m for m in ms if spread(m.mask) < 0.5]
        if len(local) < max(3, len(ms) // 4):
            return None
        heat = np.sum([m.mask for m in local], 0)
        if heat.sum() <= 0:
            return None
        heat = np.where(heat >= 0.35 * heat.max(), heat, 0)  # the core of the action, not every stray shadow
        W, H = self.size
        mh, mw = heat.shape

        def span(p):  # the middle 94% of the motion along one axis
            c = np.cumsum(p) / p.sum()
            return int(np.searchsorted(c, 0.03)), int(np.searchsorted(c, 0.97)) + 1

        x0, x1 = span(heat.sum(0))
        y0, y1 = span(heat.sum(1))
        sx, sy = W / mw, H / mh
        x0, x1, y0, y1 = x0 * sx, x1 * sx, y0 * sy, y1 * sy
        w, h = (x1 - x0) * (1 + 2 * pad), (y1 - y0) * (1 + 2 * pad)
        h = max(h, min_h * H, w * H / W)  # the frame's own shape, so a sheet's tiles stay alike
        w = h * W / H
        if w * h > max_area * W * H:
            return None
        cx, cy = (x0 + x1) / 2, (y0 + y1) / 2
        x = int(min(max(0, cx - w / 2), W - w))
        y = int(min(max(0, cy - h / 2), H - h))
        return (x, y, int(w), int(h))

    def still(self, min_seconds: float = 1.0) -> list[dict]:
        """Spans where nearly nothing moved for at least min_seconds: a frozen picture, or a held pose."""
        with self.lock:
            ms = list(self.items)
        out, start = [], None
        for m in ms + [None]:
            # Nearly nothing moves (under 0.3% of the frame) and at most a tile drifts: still to the eye.
            quiet = m is not None and m.motion < 0.003 and m.change <= 0.1
            if quiet and start is None:
                start = m.t
            elif not quiet and start is not None:
                end = (m.t if m is not None else ms[-1].t)
                if end - start >= min_seconds:
                    out.append({"from": round(start, 2), "to": round(end, 2)})
                start = None
        return out

    # -- drawing ---------------------------------------------------------------------------
    def sheet(self, k: int = 12, cols: int = 4, tile: int = 400, start=None, end=None,
              zoom: bool = True, full: dict | None = None) -> np.ndarray | None:
        """`full` maps a moment's time to its full-size frame, for sharp zoomed tiles (files can give them)."""
        picks = self.pick(k, start, end)
        if not picks:
            return None
        box = self.subject(start, end) if zoom else None
        self.last_sheet = [(m.t, box) for m, _ in picks]  # tile n is picks[n - 1], cut to box
        tiles = []
        for n, (m, why) in enumerate(picks, 1):
            img = (full or {}).get(m.t)
            if img is None:
                img = decode_jpeg(m.jpeg)
            if box is not None:
                s = img.shape[1] / self.size[0]
                x, y, w, h = box
                img = img[int(y * s):int((y + h) * s), int(x * s):int((x + w) * s)]
            h = round(img.shape[0] * tile / img.shape[1])
            img = cv2.resize(img, (tile, h), interpolation=cv2.INTER_AREA)
            label = f"#{n} {m.t:.2f}s {why}"
            cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 0, 0), 3)
            cv2.putText(img, label, (6, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1)
            tiles.append(img)
        h = max(t.shape[0] for t in tiles)
        tiles = [np.pad(t, ((0, h - t.shape[0]), (0, 0), (0, 0))) for t in tiles]
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[i:i + cols]) for i in range(0, len(tiles), cols)]
        sheet = np.vstack([np.pad(r, ((0, 2), (0, 0), (0, 0))) for r in rows])
        # The header says what part of the frame this is, so a box seen here maps back to the video.
        x, y, w, h = box if box is not None else (0, 0, *self.size)
        head = np.zeros((24, sheet.shape[1], 3), np.uint8)
        text = (f"zoomed to x={x} y={y} w={w} h={h} of {self.size[0]}x{self.size[1]}: a tile's pixel (u,v) is "
                f"video ({x}+u*{w / tile:.2f}, {y}+v*{w / tile:.2f})") if box is not None else \
            f"whole frame {self.size[0]}x{self.size[1]}: a tile's pixel (u,v) is video (u*{w / tile:.2f}, v*{w / tile:.2f})"
        cv2.putText(head, text, (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
        return np.vstack([head, sheet])

    def profile(self, buckets: int = 40) -> dict:
        """Motion over time in `buckets` digits 0-9 (9: the most this video moves), and where it peaks."""
        with self.lock:
            ms = list(self.items)
        if len(ms) < 2:
            return {}
        t0, t1 = ms[0].t, ms[-1].t
        edges = np.linspace(t0, t1, buckets + 1)
        mot = np.array([m.motion for m in ms])
        ts = np.array([m.t for m in ms])
        vals = [float(mot[(ts >= a) & (ts <= b)].max(initial=0)) for a, b in zip(edges, edges[1:])]
        top = max(vals) or 1.0
        digits = "".join(str(min(9, int(v / top * 9.999))) for v in vals)
        return {"from": round(t0, 2), "to": round(t1, 2), "step": round((t1 - t0) / buckets, 3),
                "motion": digits, "most_moving_fraction": round(top, 3),
                "peaks": [round(m.t, 2) for m, why in self.pick(12) if why == "peak"]}
