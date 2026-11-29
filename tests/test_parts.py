import numpy as np

from streamsight.attention import Goal, GoalAttention
from streamsight.gate import ChangeGate
from streamsight.memory import Memory
from streamsight.models import HashEncoder
from streamsight.sources import frames
from streamsight.tracker import MotionTracks, TargetTracker, Track
from synth import frame
import cv2


def rgb(t):
    return cv2.cvtColor(frame(t), cv2.COLOR_BGR2RGB)


def test_gate_still_moving_cut():
    g = ChangeGate()
    assert g.step(rgb(0.0)).scene_cut  # the first frame is all new
    still = g.step(rgb(0.5))
    assert not still.any and not still.regions
    g.step(rgb(6.0))
    moving = g.step(rgb(6.5))
    assert moving.any and 0 < moving.change_fraction < 0.5 and moving.regions
    assert g.step(rgb(12.2)).scene_cut


def test_gate_slow_drift_adds_up():
    g = ChangeGate()
    base = rgb(0.0)
    g.step(base)
    fired = False
    for k in range(1, 20):  # brighten one corner a little each frame
        img = base.copy().astype(np.int16)
        img[:90, :106] += 2 * k
        r = g.step(np.clip(img, 0, 255).astype(np.uint8))
        fired |= r.any
    assert fired


def test_goal_fires_once_after_persist_and_rearms():
    enc = HashEncoder()
    att = GoalAttention(enc, warmup=4)
    att.set_goals([Goal("g1", "red ball", persist=2, cooldown=0.0, verify=False)])
    q = att.goals["g1"].vector
    rng = np.random.default_rng(0)

    def emb(sim):
        v = rng.normal(size=enc.dim)
        v -= (v @ q) * q
        v = v / np.linalg.norm(v) * np.sqrt(1 - sim ** 2) + q * sim
        return v[None].astype(np.float32)

    fired = []
    seq = [0.1] * 8 + [0.6] * 4 + [0.1] * 4 + [0.6] * 3
    for t, s in enumerate(seq):
        for h in att.step(float(t), emb(s), [(0, 0, 1, 1)], ["frame"]):
            att.fired(h, float(t))
            fired.append(t)
    assert fired == [9, 17], fired  # second hot frame of each run, once per run


def test_memory_stays_bounded():
    m = Memory(window=5, sink=2, max_pictures=8)
    m.open_segment(0)
    img = np.zeros((90, 160, 3), np.uint8)
    for i in range(100):
        m.add_keyframe(float(i), np.ones(4) / 2, img, "change", important=(i % 10 == 0))
    s = m.stats()
    assert s["keyframes"] == 100 and s["pictures_kept"] <= 8
    assert m.keyframes[0].jpeg and m.keyframes[1].jpeg  # the sink
    assert all(k.jpeg for k in m.keyframes[-5:])  # the window


def test_motion_and_target_tracking(video):
    g, mt = ChangeGate(), MotionTracks()
    born = []
    tt = None
    for t, f in frames(video, fps=5):
        r = g.step(f)
        b, _ = mt.step(t, r.regions)
        born += b
        if 7.0 <= t and tt is None and r.regions:
            tt = TargetTracker(Track(99, "ball", r.regions[0], t, t), f)
        elif tt is not None and t < 11.5:
            tt.follow(t, f)
    assert born and 5 <= born[0].first_t < 7
    xs = [box[0] for _, box in tt.track.path]
    assert len(xs) > 10 and xs[-1] > xs[0] + 200, xs  # followed it rolling right
