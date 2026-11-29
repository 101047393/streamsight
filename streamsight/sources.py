"""Where frames come from: a video file, a stream URL (rtsp/http/udp), a camera index, or a folder
of numbered images. Frames are sampled at `fps`; skipped frames are only grabbed, not decoded."""
from __future__ import annotations

import time
from pathlib import Path
from typing import Iterator

import cv2
import numpy as np

IMAGE_EXT = {".png", ".jpg", ".jpeg", ".bmp", ".webp"}


def frames(source: str, fps: float = 2.0, realtime: bool = False, start: float = 0.0,
           folder_fps: float = 30.0) -> Iterator[tuple[float, np.ndarray]]:
    """Yields (seconds, RGB frame)."""
    from .browser import Browser, is_browser, session
    if is_browser(source):  # a live web page, from streamsight's own browser or one attached to
        b = session(source) or Browser(source, fps=fps)
        yield from b.stream()
        return
    p = Path(source)
    if p.is_dir():
        files = sorted(f for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        step = max(1, round(folder_fps / fps))
        t0 = time.monotonic()
        for i in range(0, len(files), step):
            t = i / folder_fps
            if t < start:
                continue
            if realtime:
                _wait(t0, t - start)
            img = cv2.imread(str(files[i]))
            if img is not None:
                yield t, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
        return

    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    if not cap.isOpened():
        raise ValueError(f"cannot open video source: {source}")
    live = not p.exists()
    src_fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if src_fps <= 0 or src_fps > 240:
        src_fps = 30.0
    if start and not live:
        _seek(cap, int(round(start * src_fps)))
    interval = 1.0 / fps
    next_t = start
    t0 = time.monotonic()
    i = int(round(start * src_fps))
    try:
        while True:
            if live:
                ok, img = cap.read()
                if not ok:
                    break
                t = time.monotonic() - t0
                if t + 1e-6 < next_t:
                    continue
            else:
                t = i / src_fps
                i += 1
                if t + 1e-6 < next_t:
                    if not cap.grab():
                        break
                    continue
                ok, img = cap.read()
                if not ok:
                    break
                if realtime:
                    _wait(t0, t - start)
            next_t += interval
            if next_t < t:
                next_t = t + interval
            yield t, cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    finally:
        cap.release()


def _seek(cap, index: int):
    """Put the capture exactly before frame `index`. Seeking by time is not exact in many files, so the
    frames are counted: from the start for a short way in, else from a seek well before the target."""
    if index <= 0:
        return
    if index > 3000:
        cap.set(cv2.CAP_PROP_POS_FRAMES, index - 300)
        got = int(cap.get(cv2.CAP_PROP_POS_FRAMES))
        if 0 <= got <= index:
            for _ in range(index - got):
                cap.grab()
            return
        cap.set(cv2.CAP_PROP_POS_FRAMES, 0)
    for _ in range(index):
        if not cap.grab():
            break


def read_at(source: str, t: float):
    """The frame of a file at time t, exactly (the one whose index is round(t * fps)), as RGB."""
    cap = cv2.VideoCapture(source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
        _seek(cap, int(round(max(0.0, t) * fps)))
        ok, img = cap.read()
        return cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if ok else None
    finally:
        cap.release()


def _wait(t0: float, t: float):
    d = t0 + t - time.monotonic()
    if d > 0:
        time.sleep(d)


def probe(source: str) -> dict:
    from .browser import is_browser
    if is_browser(source):
        return {"kind": "stream", "browser": True, "size": [1280, 720]}
    p = Path(source)
    if p.is_dir():
        n = sum(1 for f in p.iterdir() if f.suffix.lower() in IMAGE_EXT)
        return {"kind": "images", "frames": n}
    cap = cv2.VideoCapture(int(source) if source.isdigit() else source)
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 0
        n = cap.get(cv2.CAP_PROP_FRAME_COUNT) or 0
        return {"kind": "file" if p.exists() else "stream", "fps": round(fps, 2), "frames": int(n),
                "duration": round(n / fps, 2) if fps else None,
                "size": [int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))]}
    finally:
        cap.release()
