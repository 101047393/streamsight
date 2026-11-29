"""A square glides smoothly and, once, jumps: both the file and the live analysis must find that frame."""
import cv2
import numpy as np

from streamsight.continuity import Online, analyse

FPS, N, POP = 30, 90, 45


def make(path):
    out = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"mp4v"), FPS, (320, 180))
    rng = np.random.default_rng(3)
    bg = np.clip(120 + rng.normal(0, 4, (180, 320, 3)), 0, 255).astype(np.uint8)
    for i in range(N):
        img = bg.copy()
        x = 40 + i * 2 + (60 if i >= POP else 0)  # smooth, then a jump of 60 px at frame POP
        cv2.rectangle(img, (x, 70), (x + 30, 110), (30, 30, 220), -1)
        out.write(img)
    out.release()
    return path


def test_file_and_live_find_the_jump(tmp_path):
    video = make(str(tmp_path / "pop.mp4"))
    top = analyse(video, fps=FPS)["odd"][0]
    assert abs(top["t"] - POP / FPS) < 1.5 / FPS, top
    from streamsight.sources import frames
    on, found = Online(warmup=10), []
    for t, rgb in frames(video, fps=FPS):
        found += on.step(t, rgb)
    best = max(found, key=lambda o: o.score)
    assert abs(best.t - POP / FPS) < 1.5 / FPS, [(o.t, o.score) for o in found]
    x, y, w, h = best.box
    assert x < 40 + POP * 2 + 90 and x + w > 40 + POP * 2  # where the square was and went
