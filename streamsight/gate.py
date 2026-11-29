"""Layer 0: what changed, for almost nothing.

The frame is cut into a grid of tiles. Each tile is compared with the tile as it was when it was
last *encoded* (not the previous frame), so slow drift adds up until it is worth looking at
again, and a tile that has not changed keeps its old embedding (STC's cache, at tile grain).
A frame-to-frame difference gives the moving regions, the proposals for attention and tracking.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np

Box = tuple[int, int, int, int]  # x, y, w, h in full-frame pixels


@dataclass
class GateResult:
    changed: np.ndarray  # (rows, cols) bool: tiles to encode again
    change_fraction: float
    scene_cut: bool
    motion: float  # fraction of the frame moving since the previous analysed frame
    regions: list[Box] = field(default_factory=list)  # moving since the previous analysed frame
    changes: list[Box] = field(default_factory=list)  # changed since last encoded: slow or settled change

    @property
    def any(self) -> bool:
        return bool(self.changed.any())


class ChangeGate:
    def __init__(self, cols: int = 6, rows: int = 4, width: int = 320, tile_threshold: float = 7.0,
                 motion_threshold: int = 18, cut_fraction: float = 0.7, min_region: float = 0.002):
        self.cols, self.rows, self.width = cols, rows, width
        self.tile_threshold = tile_threshold
        self.motion_threshold = motion_threshold
        self.cut_fraction = cut_fraction
        self.min_region = min_region
        self.reference: np.ndarray | None = None  # small grey image as last encoded, per tile
        self.previous: np.ndarray | None = None
        self.previous_hist: np.ndarray | None = None
        self.scale = 1.0
        self.regions_last: list[Box] = []
        self.mask_last: np.ndarray | None = None

    def _small(self, rgb: np.ndarray) -> np.ndarray:
        h, w = rgb.shape[:2]
        self.scale = w / self.width
        small = cv2.resize(rgb, (self.width, max(1, round(h / self.scale))), interpolation=cv2.INTER_AREA)
        return cv2.GaussianBlur(small, (5, 5), 0)  # colour kept: a red ball on a brown floor is the same grey

    def tile_boxes(self, shape) -> list[list[Box]]:
        h, w = shape[:2]
        xs = np.linspace(0, w, self.cols + 1).astype(int)
        ys = np.linspace(0, h, self.rows + 1).astype(int)
        return [[(int(xs[c]), int(ys[r]), int(xs[c + 1] - xs[c]), int(ys[r + 1] - ys[r])) for c in range(self.cols)] for r in range(self.rows)]

    def _tiles_changed(self, diff: np.ndarray) -> np.ndarray:
        """A tile has changed if it changed a little all over, or a lot in a small part (a small object)."""
        h, w = diff.shape
        ys = np.linspace(0, h, self.rows + 1).astype(int)
        xs = np.linspace(0, w, self.cols + 1).astype(int)
        big = diff > 3 * self.tile_threshold
        out = np.zeros((self.rows, self.cols), bool)
        for r in range(self.rows):
            for c in range(self.cols):
                d = diff[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
                out[r, c] = d.mean() > self.tile_threshold or big[ys[r]:ys[r + 1], xs[c]:xs[c + 1]].mean() > 0.02
        return out

    def step(self, rgb: np.ndarray) -> GateResult:
        small = self._small(rgb)
        hist = cv2.calcHist([small], [0, 1, 2], None, [8, 8, 8], [0, 256] * 3)
        cv2.normalize(hist, hist)
        if self.reference is None or self.reference.shape != small.shape:
            self.reference, self.previous, self.previous_hist = small.copy(), small, hist
            full = np.ones((self.rows, self.cols), bool)
            return GateResult(full, 1.0, True, 0.0, [])

        acc = cv2.absdiff(small, self.reference).max(2)
        changed = self._tiles_changed(acc)
        fraction = float(changed.mean())
        corr = float(cv2.compareHist(self.previous_hist, hist, cv2.HISTCMP_CORREL))
        cut = fraction >= self.cut_fraction and corr < 0.8

        moving = cv2.absdiff(small, self.previous).max(2) > self.motion_threshold
        moving = cv2.morphologyEx(moving.astype(np.uint8), cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))
        moving = cv2.dilate(moving, np.ones((3, 3), np.uint8))
        motion = float(moving.mean())
        self.mask_last = None if cut else moving  # where it moved, at the gate's small size
        regions: list[Box] = []
        if not cut and motion > 0:
            n, _, stats, _ = cv2.connectedComponentsWithStats(moving, connectivity=8)
            area_min = self.min_region * moving.size
            for i in range(1, n):
                x, y, w, h, a = stats[i]
                if a >= area_min:
                    s = self.scale
                    regions.append((int(x * s), int(y * s), int(w * s), int(h * s)))
            regions.sort(key=lambda b: -b[2] * b[3])

        changes = [] if cut else self._boxes(acc > 2 * self.tile_threshold, changed, small.shape)

        # The reference moves on only where we are about to encode again.
        if cut:
            self.reference = small.copy()
            changed[:] = True
        else:
            ys = np.linspace(0, small.shape[0], self.rows + 1).astype(int)
            xs = np.linspace(0, small.shape[1], self.cols + 1).astype(int)
            for r, c in zip(*np.nonzero(changed)):
                self.reference[ys[r]:ys[r + 1], xs[c]:xs[c + 1]] = small[ys[r]:ys[r + 1], xs[c]:xs[c + 1]]
        self.previous, self.previous_hist = small, hist
        self.regions_last = regions[:8]
        return GateResult(changed, fraction, cut, motion, regions[:8], changes)

    def _boxes(self, mask: np.ndarray, tiles: np.ndarray, shape) -> list[Box]:
        """Boxes round what changed, within changed tiles only, in full-frame pixels."""
        if not mask.any():
            return []
        H, W = shape[:2]
        keep = cv2.resize(tiles.astype(np.uint8), (W, H), interpolation=cv2.INTER_NEAREST)
        m = (mask & keep.astype(bool)).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((2, 2), np.uint8))
        m = cv2.dilate(m, np.ones((9, 9), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        out = []
        for i in range(1, n):
            x, y, w, h, a = st[i]
            if a >= self.min_region * m.size:
                s = self.scale
                out.append((int(x * s), int(y * s), int(w * s), int(h * s)))
        out.sort(key=lambda b: -b[2] * b[3])
        return out[:6]


def crop(rgb: np.ndarray, box: Box, margin: float = 0.0) -> np.ndarray:
    x, y, w, h = box
    mx, my = int(w * margin), int(h * margin)
    H, W = rgb.shape[:2]
    x0, y0 = max(0, x - mx), max(0, y - my)
    x1, y1 = min(W, x + w + mx), min(H, y + h + my)
    return rgb[y0:y1, x0:x1]


def iou(a: Box, b: Box) -> float:
    ax1, ay1, bx1, by1 = a[0] + a[2], a[1] + a[3], b[0] + b[2], b[1] + b[3]
    iw = max(0, min(ax1, bx1) - max(a[0], b[0]))
    ih = max(0, min(ay1, by1) - max(a[1], b[1]))
    inter = iw * ih
    union = a[2] * a[3] + b[2] * b[3] - inter
    return inter / union if union else 0.0
