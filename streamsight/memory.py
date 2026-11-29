"""Layer 3: a memory of the video that stays the same size however long the video is.

- Short-term: the last `window` keyframes with their pictures (StreamingVLM's sliding window),
  and the first `sink` keyframes kept for good (its attention sink: how the video began).
- Long-term: everything older is kept as words and vectors only (ProVideLLM): each segment's
  caption, the events, each keyframe's embedding. Pictures are kept past the window only for
  keyframes that matter (an event, a scene cut), up to `max_pictures`.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class Keyframe:
    id: int
    t: float
    emb: np.ndarray
    jpeg: bytes | None
    reason: str  # "start", "cut", "change", "event", "interval"
    caption: str | None = None
    caption_emb: np.ndarray | None = None
    important: bool = False

    def info(self) -> dict:
        return {"id": self.id, "t": round(self.t, 2), "reason": self.reason, "caption": self.caption,
                "picture": self.jpeg is not None}


@dataclass
class Segment:
    id: int
    start: float
    end: float
    keyframes: list[int] = field(default_factory=list)
    caption: str | None = None
    motion: float = 0.0

    def info(self) -> dict:
        return {"id": self.id, "start": round(self.start, 2), "end": round(self.end, 2), "caption": self.caption,
                "keyframes": self.keyframes, "activity": round(self.motion, 3)}


def encode_jpeg(rgb: np.ndarray, width: int = 640, quality: int = 80) -> bytes:
    h, w = rgb.shape[:2]
    if w > width:
        rgb = cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, quality])
    return buf.tobytes()


def decode_jpeg(data: bytes) -> np.ndarray:
    return cv2.cvtColor(cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)


class Memory:
    def __init__(self, window: int = 24, sink: int = 2, max_pictures: int = 200, picture_width: int = 640):
        self.window, self.sink, self.max_pictures = window, sink, max_pictures
        self.picture_width = picture_width
        self.keyframes: list[Keyframe] = []
        self.segments: list[Segment] = []
        self.lock = threading.RLock()

    # -- writing ---------------------------------------------------------------------------
    def add_keyframe(self, t: float, emb: np.ndarray, rgb: np.ndarray, reason: str, important: bool = False) -> Keyframe:
        with self.lock:
            kf = Keyframe(len(self.keyframes), t, emb, encode_jpeg(rgb, self.picture_width), reason, important=important)
            self.keyframes.append(kf)
            if self.segments:
                self.segments[-1].keyframes.append(kf.id)
            self._evict()
            return kf

    def open_segment(self, t: float) -> Segment:
        with self.lock:
            if self.segments:
                self.segments[-1].end = max(self.segments[-1].end, t)
            seg = Segment(len(self.segments), t, t)
            self.segments.append(seg)
            return seg

    def touch(self, t: float, motion: float):
        with self.lock:
            if self.segments:
                s = self.segments[-1]
                s.end = t
                s.motion = max(s.motion, motion)

    def _evict(self):
        n = len(self.keyframes)
        keep_from = n - self.window
        for k in self.keyframes[self.sink:max(self.sink, keep_from)]:
            if k.jpeg is not None and not k.important:
                k.jpeg = None
        pictured = [k for k in self.keyframes[self.sink:max(self.sink, keep_from)] if k.jpeg is not None]
        over = len([k for k in self.keyframes if k.jpeg is not None]) - self.max_pictures
        for k in pictured[:max(0, over)]:
            k.jpeg = None

    # -- reading ---------------------------------------------------------------------------
    def nearest(self, t: float, picture: bool = True) -> Keyframe | None:
        with self.lock:
            c = [k for k in self.keyframes if k.jpeg is not None or not picture]
            return min(c, key=lambda k: abs(k.t - t)) if c else None

    def search(self, q: np.ndarray, k: int = 3, start: float | None = None, end: float | None = None) -> list[tuple[float, Keyframe]]:
        with self.lock:
            scored = []
            for kf in self.keyframes:
                if (start is not None and kf.t < start) or (end is not None and kf.t > end):
                    continue
                s = float(kf.emb @ q)
                if kf.caption_emb is not None:
                    s = max(s, float(kf.caption_emb @ q) * 0.9)
                scored.append((s, kf))
            scored.sort(key=lambda x: -x[0])
            # One result per stretch of video: neighbouring keyframes say the same thing.
            out: list[tuple[float, Keyframe]] = []
            for s, kf in scored:
                if all(abs(kf.t - o.t) > 1.5 for _, o in out):
                    out.append((s, kf))
                if len(out) == k:
                    break
            return out

    def stats(self) -> dict:
        with self.lock:
            return {"keyframes": len(self.keyframes), "pictures_kept": sum(k.jpeg is not None for k in self.keyframes),
                    "captioned": sum(k.caption is not None for k in self.keyframes), "segments": len(self.segments),
                    "picture_bytes": sum(len(k.jpeg) for k in self.keyframes if k.jpeg)}
