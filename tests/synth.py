"""A 20 s test video whose contents are known: a still room (0-5 s), a red ball rolls in and across
(5-12 s), a cut to a blue scene with a white box sliding (12-16 s), then still again (16-20 s)."""
import cv2
import numpy as np

W, H, FPS, SECONDS = 640, 360, 30, 20


def room() -> np.ndarray:
    rng = np.random.default_rng(1)
    img = np.full((H, W, 3), (150, 140, 125), np.uint8)
    img[int(H * 0.65):] = (90, 80, 70)  # floor
    for x in range(0, W, 80):
        cv2.line(img, (x, 0), (x, int(H * 0.65)), (130, 120, 110), 2)
    noise = rng.integers(-6, 7, img.shape, dtype=np.int16)
    return np.clip(img.astype(np.int16) + noise, 0, 255).astype(np.uint8)


def blue() -> np.ndarray:
    g = np.linspace(60, 200, W, dtype=np.uint8)[None, :, None]
    img = np.zeros((H, W, 3), np.uint8)
    img[:] = g
    img[..., 0] = 220  # BGR: blue
    return img


def frame(t: float) -> np.ndarray:
    if t < 12:
        img = room()
        if 5 <= t < 12:
            x = int(-40 + (t - 5) / 7 * (W + 80))
            cv2.circle(img, (x, int(H * 0.72)), 36, (30, 30, 220), -1)  # BGR red
    else:
        img = blue()
        x = int(80 + min(t - 12, 4) / 4 * (W - 240))
        cv2.rectangle(img, (x, 140), (x + 80, 220), (245, 245, 245), -1)
    return img


def make_video(path: str) -> str:
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    for i in range(FPS * SECONDS):
        t = i / FPS
        out.write(frame(t))
    out.release()
    return path
