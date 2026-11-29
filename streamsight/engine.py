"""The watcher: one video, perceived continuously in a thread of its own.

Per sampled frame:  gate -> (nothing changed: stop here) -> encode only changed tiles, moving
regions and, now and then, the whole frame -> goal attention -> keyframes and segments into
memory -> tracks. The VLM runs in a second thread, off the perception path, on a queue: checking
goal hits first, then captioning segments for the timeline.
"""
from __future__ import annotations

import queue
from collections import deque
import threading
import time
import traceback
from dataclasses import dataclass, field

import cv2
import numpy as np

from .attention import Goal, GoalAttention, Hit
from .gate import Box, ChangeGate, crop
from .memory import Memory, decode_jpeg
from .moments import Moments
from .models import Encoder
from .sources import frames, probe
from .tracker import MotionTracks, TargetTracker, Track, proposals

WAKE_KINDS = {"goal", "ended", "error", "track_lost"}


@dataclass
class Settings:
    fps: float = 2.0
    realtime: bool = False
    start: float = 0.0
    grid: tuple[int, int] = (6, 4)  # cols, rows
    tile_threshold: float = 7.0
    keyframe_every: float = 2.0  # at most one ordinary keyframe this often...
    novelty: float = 0.04  # ...and only if it differs this much (1 - cosine) from the last
    segment_max: float = 20.0  # a segment is closed (and captioned) at a cut or after this long
    caption: bool = True
    verify: bool = True
    max_regions: int = 4
    focus_min: float = 0.18  # a focus crop is at least this part of the frame's height: the thing and its context
    focus_seconds: float = 1.0  # what was in focus stays looked at this long
    lookback: float = 3.0  # seconds of frames kept to find what a place looked like before it changed
    pan_fraction: float = 0.6  # this much of the frame changed at once, and no cut: the camera is moving
    window: int = 24
    max_pictures: int = 200


@dataclass
class Stats:
    started: float = field(default_factory=time.monotonic)
    frames_read: int = 0
    frames_gated: int = 0
    crops_encoded: int = 0
    tiles_reused: int = 0
    vlm_calls: int = 0
    vlm_seconds: float = 0.0
    video_t: float = 0.0
    hits_rejected: int = 0

    def info(self, tiles: int) -> dict:
        wall = time.monotonic() - self.started
        dense = self.frames_read * (1 + tiles)  # encoding every tile and the frame of every sampled frame
        return {"video_seconds": round(self.video_t, 2), "wall_seconds": round(wall, 2),
                "speed_x_realtime": round(self.video_t / wall, 2) if wall > 0 else None,
                "frames_read": self.frames_read, "frames_skipped_unchanged": self.frames_gated,
                "crops_encoded": self.crops_encoded, "crops_if_dense": dense,
                "encode_saving": f"{100 * (1 - self.crops_encoded / dense):.0f}%" if dense else None,
                "vlm_calls": self.vlm_calls, "vlm_seconds": round(self.vlm_seconds, 1),
                "goal_hits_rejected_by_vlm": self.hits_rejected}


class Watcher:
    def __init__(self, id: str, source: str, encoder: Encoder, captioner=None, goals: list[Goal] | None = None,
                 settings: Settings | None = None):
        self.id, self.source = id, source
        self.s = settings or Settings()
        self.encoder, self.captioner = encoder, captioner
        self.gate = ChangeGate(cols=self.s.grid[0], rows=self.s.grid[1], tile_threshold=self.s.tile_threshold)
        self.attention = GoalAttention(encoder)
        self.attention.set_goals(goals or [])
        self.memory = Memory(window=self.s.window, max_pictures=self.s.max_pictures)
        # A web page is read for its text: keep its pictures at full size, or small print is lost.
        self.moments = Moments(width=1280) if source.startswith(("browser:", "browser-cdp:")) else Moments()
        self.motion = MotionTracks()
        self.targets: dict[int, TargetTracker] = {}
        self.stats = Stats()
        self.events: list[dict] = []
        self.cond = threading.Condition()
        self.done = threading.Event()
        self._stop = threading.Event()
        self._vlm: queue.PriorityQueue = queue.PriorityQueue()
        self._vlm_n = 0
        self._tile_emb: np.ndarray | None = None
        self._flat: list[Box] = []
        self._gemb: np.ndarray | None = None
        self._stale = False
        self._focus: list[tuple[float, Box, np.ndarray]] = []
        self._open_changes: list[dict] = []
        self._change_frames: dict[int, dict] = {}
        self._recent: deque = deque()
        self._online = None
        self._last_rgb: np.ndarray | None = None
        self._last_t = 0.0
        self._pending_track: list[tuple[str, threading.Event, dict]] = []
        try:
            self.info = probe(source)
        except Exception:
            self.info = {}
        if self.info.get("kind") not in ("file", "images"):  # live: continuity as it plays
            from .continuity import Online
            self._online = Online()
        self._thread = threading.Thread(target=self._run, daemon=True, name=f"watch-{id}")
        self._vthread = threading.Thread(target=self._vlm_loop, daemon=True, name=f"vlm-{id}")

    # -- control -------------------------------------------------------------------------
    def start(self) -> "Watcher":
        self._vthread.start()
        self._thread.start()
        return self

    def stop(self):
        self._stop.set()

    def set_goals(self, goals: list[Goal]):
        self.attention.set_goals(goals)

    def emit(self, kind: str, t: float, text: str, **extra) -> dict:
        with self.cond:
            ev = {"seq": len(self.events) + 1, "t": round(t, 2), "kind": kind, "text": text, **extra}
            self.events.append(ev)
            self.cond.notify_all()
            return ev

    def wait(self, after: int, timeout: float, kinds: set[str] | None = None) -> list[dict]:
        kinds = kinds or WAKE_KINDS
        end = time.monotonic() + timeout
        with self.cond:
            while True:
                new = [e for e in self.events[after:] if e["kind"] in kinds]
                left = end - time.monotonic()
                if new or left <= 0 or (self.done.is_set() and self._vlm.unfinished_tasks == 0):
                    return new
                self.cond.wait(min(left, 1.0))

    # -- perception ----------------------------------------------------------------------
    def _run(self):
        try:
            self.emit("started", self.s.start, f"watching {self.source}", source=self.info)
            last_kf_t, last_kf_emb = -1e9, None
            seg = None
            for t, rgb in frames(self.source, self.s.fps, self.s.realtime, self.s.start):
                if self._stop.is_set():
                    break
                self.stats.frames_read += 1
                self.stats.video_t = t
                self._last_rgb, self._last_t = rgb, t
                self._recent.append((t, rgb))
                while self._recent and t - self._recent[0][0] > self.s.lookback:
                    self._recent.popleft()
                self._serve_track_requests(t, rgb)
                for tt in list(self.targets.values()):
                    was = tt.track.lost
                    tt.follow(t, rgb)
                    if tt.track.lost and not was:
                        self.emit("track_lost", t, f"lost sight of {tt.track.label}", track=tt.track.summary())

                if self._online is not None:
                    for o in self._online.step(t, rgb):
                        self.emit("odd", o.t, f"the motion stops being continuous ({o.kind})",
                                  odd_kind=o.kind, score=round(o.score, 1), box=list(o.box))
                g = self.gate.step(rgb)
                self.moments.add(t, rgb, g.motion, g.change_fraction, g.regions + g.changes, self.gate.mask_last)
                self._close_changes(t)
                self._focus = [f for f in self._focus if t - f[0] <= self.s.focus_seconds]
                if not g.any and not g.regions:
                    self.stats.frames_gated += 1
                    self.memory.touch(t, 0.0)
                    if self._tile_emb is not None and self.attention.goals and not self._stale:
                        # Nothing new to encode, but the goals still look at the cached picture (and at
                        # what was in focus a moment ago): their baselines keep building, a hit holds.
                        self._attend(t, rgb, *self._cached_view(rgb), None, self._gemb)
                    continue

                tiles = self.gate.tile_boxes(rgb.shape)
                flat = [b for row in tiles for b in row]
                if self._tile_emb is None or g.scene_cut:
                    self._tile_emb = np.zeros((len(flat), self.encoder.dim), np.float32)
                    self._stale = False
                # A moving camera changes every tile: encoding them would buy nothing, so only the
                # whole frame is looked at until it settles, then every tile once.
                panning = g.change_fraction >= self.s.pan_fraction and not g.scene_cut
                if panning:
                    changed_idx, self._stale = [], True
                elif self._stale:
                    changed_idx, self._stale = list(range(len(flat))), False
                else:
                    changed_idx = [i for i, c in enumerate(g.changed.ravel()) if c]
                self.stats.tiles_reused += len(flat) - len(changed_idx)

                # Focus: where something moved or changed, cropped close enough for CLIP to see it.
                focus: list[Box] = []
                if not panning:
                    for b in g.regions + g.changes:
                        b = _grow(b, rgb.shape, self.s.focus_min)
                        if all(_iou(b, o) < 0.5 for o in focus):
                            focus.append(b)
                focus = focus[: self.s.max_regions]
                self._report_changes(t, rgb, g, panning)

                want_global = panning or g.scene_cut or seg is None or g.change_fraction >= 0.25 or t - last_kf_t >= self.s.keyframe_every
                crops = [crop(rgb, flat[i], 0.15) for i in changed_idx] + [crop(rgb, b) for b in focus]
                if want_global:
                    crops.append(rgb)
                embs = self.encoder.images(crops)
                self.stats.crops_encoded += len(crops)
                nt = len(changed_idx)
                for k, i in enumerate(changed_idx):
                    self._tile_emb[i] = embs[k]
                for k, b in enumerate(focus):
                    self._focus.append((t, b, embs[nt + k]))
                if want_global:
                    gemb = embs[-1]
                else:  # the frame as the mean of its tiles, cached and fresh: no extra encode
                    m = self._tile_emb.mean(0)
                    gemb = m / max(np.linalg.norm(m), 1e-8)
                self._flat, self._gemb = flat, gemb

                # Segments and keyframes.
                if seg is None or g.scene_cut or t - seg.start >= self.s.segment_max:
                    if seg is not None:
                        self._caption_segment(seg.id)
                    seg = self.memory.open_segment(t)
                    if g.scene_cut and self.stats.frames_read > 1:
                        self.emit("scene_cut", t, "the scene changed", segment=seg.id)
                self.memory.touch(t, g.motion)
                novel = last_kf_emb is None or 1 - float(gemb @ last_kf_emb) >= self.s.novelty
                kf = None
                local = bool(g.changes) and not panning  # a change in one place barely moves the frame's vector
                if g.scene_cut or not seg.keyframes or ((novel or local) and t - last_kf_t >= self.s.keyframe_every):
                    reason = "start" if self.stats.frames_read == 1 else ("cut" if g.scene_cut else "change")
                    kf = self.memory.add_keyframe(t, gemb, rgb, reason, important=g.scene_cut)
                    last_kf_t, last_kf_emb = t, gemb

                # Goal attention over the whole tile cache (fresh tiles and reused ones alike, so every
                # frame is scored over the same picture), what is in focus, and the frame.
                kf2 = self._attend(t, rgb, *self._cached_view(rgb), kf, gemb)
                if kf2 is not kf:
                    last_kf_t, last_kf_emb = t, gemb

                born, ended = self.motion.step(t, g.regions)
                for tr in born:
                    self.emit("object_appeared", t, "something started moving", track=tr.id, box=list(tr.box))
                for tr in ended:
                    self.emit("object_left", t, "a moving thing stopped or left", track=tr.id, box=list(tr.box),
                              since=round(tr.first_t, 2))
            self._close_changes(float("inf"))
            if seg is not None:
                self._caption_segment(seg.id)
        except Exception as e:  # report it, do not die silently
            self.emit("error", self._last_t, f"{type(e).__name__}: {e}", trace=traceback.format_exc()[-1500:])
        finally:
            from .browser import session
            if session(self.source) is not None:
                session(self.source).stop()
            self._vlm.join()
            self.done.set()
            self.emit("ended", self.stats.video_t, "the video ended" if not self._stop.is_set() else "stopped",
                      stats=self.stats.info(self.s.grid[0] * self.s.grid[1]))

    def _cached_view(self, rgb):
        embs, boxes, sources = [], [], []
        if not self._stale:
            embs.append(self._tile_emb)
            boxes += self._flat
            sources += ["tile"] * len(self._flat)
        for _, b, e in self._focus:
            embs.append(e[None])
            boxes.append(b)
            sources.append("focus")
        embs.append(self._gemb[None])
        boxes.append((0, 0, rgb.shape[1], rgb.shape[0]))
        sources.append("frame")
        return np.concatenate(embs), boxes, sources

    def _report_changes(self, t, rgb, g, panning):
        """A `change` event per place where the picture changed, merged while it goes on changing there."""
        if panning or g.scene_cut or g.change_fraction > 0.5:
            return
        for b in g.changes:
            for ev in reversed(self._open_changes):
                box = tuple(ev["box"])
                if t - ev["until"] <= 1.0 and (_iou(b, box) > 0.1 or _inside(b, box)):
                    x0, y0 = min(ev["box"][0], b[0]), min(ev["box"][1], b[1])
                    x1 = max(ev["box"][0] + ev["box"][2], b[0] + b[2])
                    y1 = max(ev["box"][1] + ev["box"][3], b[1] + b[3])
                    ev["box"] = [x0, y0, x1 - x0, y1 - y0]
                    ev["until"] = round(t, 2)
                    self._change_frames[ev["seq"]]["after"] = (t, rgb)
                    break
            else:
                ev = self.emit("change", t, "the picture changed here", box=list(b), until=round(t, 2))
                self._open_changes.append(ev)
                self._change_frames[ev["seq"]] = {"before": None, "after": (t, rgb), "event": ev,
                                                  "past": [f for f in self._recent if f[0] < t]}

    def _close_changes(self, t):
        """A change has settled once nothing changed there for a second: now ask what it was."""
        for ev in [e for e in self._open_changes if t - e["until"] > 1.0]:
            self._open_changes.remove(ev)
            fr = self._change_frames[ev["seq"]]
            fr["after"] = (self._last_t, self._last_rgb) if t == float("inf") else fr["after"]
            fr["before"] = self._before(fr)
            if self.attention.goals and self.captioner is not None and self.s.verify:
                self._queue(0, ("change", ev["seq"]))

    def _before(self, fr):
        """The picture before the change: of the frames just before it began, the one that differs most,
        in that place, from how it ended up (so a change already under way is not taken for 'before')."""
        ev, (ta, after), past = fr["event"], fr["after"], fr.pop("past")
        if not past:
            return fr["after"]
        x, y, w, h = ev["box"]
        a = cv2.resize(after[y:y + h, x:x + w], (32, 32)).astype(np.int16)
        return max(past, key=lambda f: float(np.abs(cv2.resize(f[1][y:y + h, x:x + w], (32, 32)).astype(np.int16) - a).mean()))

    def _check_change(self, seq):
        """Each goal, asked of the place before and after it changed. Only after-yes, before-no counts:
        a small VLM says yes to too much, and the picture before is the control."""
        fr = self._change_frames[seq]
        ev, (tb, before), (ta, after) = fr["event"], fr["before"], fr["after"]
        box = _grow(tuple(ev["box"]), after.shape, 0.33)
        A, B = crop(after, box), crop(before, box)
        for g in self.attention.goals.values():
            q = f"Is there {g.text} in this image? Answer yes or no."
            yes_after = self.ask_vlm(A, q, 3).lower().startswith("yes")
            yes_before = yes_after and self.ask_vlm(B, q, 3).lower().startswith("yes")
            info = {"goal": g.id, "goal_text": g.text, "box": ev["box"], "where": "change", "change": seq,
                    "before_t": round(tb, 2), "after_t": round(ta, 2)}
            if yes_after and not yes_before:
                kf = self.memory.add_keyframe(ta, self._gemb if self._gemb is not None else np.zeros(self.encoder.dim, np.float32),
                                              after, "event", important=True)
                info["keyframe"] = kf.id
                self.emit("goal", ev["t"], f"{g.text}: appeared here between {tb:.1f}s and {ta:.1f}s",
                          verified=True, **info)
            elif yes_after:
                self.stats.hits_rejected += 1
                self.emit("goal_rejected", ev["t"], f"{g.text}: the VLM said yes after, but yes before as well", **info)

    def contact_sheet(self, k: int = 8, width: int = 900) -> np.ndarray | None:
        """One picture of every change: before | after, the place outlined, with its times."""
        rows = []
        done = [(q, f) for q, f in list(self._change_frames.items()) if f["before"] is not None]
        for seq, fr in done[:k]:
            ev, (tb, before), (ta, after) = fr["event"], fr["before"], fr["after"]
            box = _grow(tuple(ev["box"]), after.shape, 0.45)
            half = width // 2
            pair = []
            for (tt, img), label in (((tb, before), "before"), ((ta, after), "after")):
                c = crop(img, box).copy()
                x, y, w, h = ev["box"]
                cv2.rectangle(c, (x - box[0], y - box[1]), (x - box[0] + w, y - box[1] + h), (255, 220, 0), 2)
                c = cv2.resize(c, (half, round(c.shape[0] * half / c.shape[1])))
                cv2.putText(c, f"#{seq} {label} {tt:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4)
                cv2.putText(c, f"#{seq} {label} {tt:.1f}s", (8, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                pair.append(c)
            h = min(p.shape[0] for p in pair)
            rows.append(np.hstack([p[:h] for p in pair]))
        if not rows:
            return None
        return np.vstack([np.pad(r, ((0, 4), (0, width - r.shape[1]), (0, 0))) for r in rows])

    def _attend(self, t, rgb, embs, boxes, sources, kf, gemb):
        for hit in self.attention.step(t, embs, boxes, sources):
            self.attention.fired(hit, t)
            if kf is None:
                kf = self.memory.add_keyframe(t, gemb, rgb, "event", important=True)
            else:
                kf.important = True
            self._on_hit(hit, t, rgb, kf.id)
        return kf

    def _on_hit(self, hit: Hit, t: float, rgb: np.ndarray, kf_id: int):
        info = {"goal": hit.goal.id, "goal_text": hit.goal.text, "score": round(hit.score, 3), "z": round(hit.zscore, 1),
                "box": list(hit.box), "where": hit.source, "keyframe": kf_id}
        if self.captioner is None or not (self.s.verify and hit.goal.verify):
            self.emit("goal", t, f"possibly: {hit.goal.text}", verified=False, **info)
            return
        region = rgb if hit.source == "frame" else crop(rgb, _grow(hit.box, rgb.shape), 0.0)
        self._queue(0, ("verify", t, region, rgb, info))

    def _caption_segment(self, seg_id: int):
        if self.captioner is not None and self.s.caption:
            self._queue(1, ("segment", seg_id))

    def _queue(self, prio: int, job):
        self._vlm_n += 1
        self._vlm.put((prio, self._vlm_n, job))

    # -- the VLM's own thread -------------------------------------------------------------
    def _vlm_loop(self):
        while True:
            _, _, job = self._vlm.get()
            try:
                if job[0] == "verify":
                    self._verify(*job[1:])
                elif job[0] == "change":
                    self._check_change(job[1])
                elif job[0] == "segment":
                    self._caption(job[1])
            except Exception as e:
                self.emit("error", self._last_t, f"vlm: {type(e).__name__}: {e}")
            finally:
                self._vlm.task_done()

    def ask_vlm(self, rgb: np.ndarray, question: str, tokens: int = 48) -> str:
        t0 = time.monotonic()
        ans = self.captioner.ask(rgb, question, tokens)
        self.stats.vlm_calls += 1
        self.stats.vlm_seconds += time.monotonic() - t0
        return ans

    def _verify(self, t, region, rgb, info):
        yn = self.ask_vlm(region, f"Is there {info['goal_text']} in this image? Answer yes or no.", 3).lower()
        if not yn.startswith("yes"):
            self.stats.hits_rejected += 1
            self.emit("goal_rejected", t, f"looked like {info['goal_text']}, the VLM said no", **info)
            return
        what = self.ask_vlm(rgb, f"Briefly describe {info['goal_text']} in this image and what is happening.", 40)
        kf = self.memory.keyframes[info["keyframe"]]
        if kf.caption is None:
            kf.caption, kf.caption_emb = what, self.encoder.text(what)
        self.emit("goal", t, what, verified=True, **info)

    def _caption(self, seg_id: int):
        mem = self.memory
        with mem.lock:
            seg = mem.segments[seg_id]
            kfs = [mem.keyframes[i] for i in seg.keyframes if mem.keyframes[i].jpeg is not None]
        if not kfs:
            return
        mean = np.mean([k.emb for k in kfs], 0)
        kf = max(kfs, key=lambda k: float(k.emb @ mean))  # the most typical frame of the segment
        if kf.caption is None:
            cap = self.ask_vlm(decode_jpeg(kf.jpeg), "Describe what is happening in this image in one sentence.", 40)
            kf.caption, kf.caption_emb = cap, self.encoder.text(cap)
        seg.caption = kf.caption
        self.emit("segment", seg.start, seg.caption, segment=seg.info())

    # -- comparing two moments -----------------------------------------------------------
    def compare(self, t0: float, t1: float, describe: bool = True, k: int = 3) -> dict:
        """Where the picture differs between two moments (their nearest kept keyframes), and what is there."""
        a, b = self.memory.nearest(t0), self.memory.nearest(t1)
        if a is None or b is None:
            return {"error": "no keyframes kept near those times"}
        A, B = decode_jpeg(a.jpeg), decode_jpeg(b.jpeg)
        if A.shape != B.shape:
            B = cv2.resize(B, (A.shape[1], A.shape[0]))
        d = cv2.GaussianBlur(cv2.absdiff(A, B).max(2), (5, 5), 0)
        m = (d > 25).astype(np.uint8)
        m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
        m = cv2.dilate(m, np.ones((15, 15), np.uint8))
        n, _, st, _ = cv2.connectedComponentsWithStats(m, connectivity=8)
        full = (self.info.get("size") or [A.shape[1], A.shape[0]])
        sx = full[0] / A.shape[1]
        areas = sorted(((st[i][4], i) for i in range(1, n) if st[i][4] > 0.001 * m.size), reverse=True)[:k]
        out = {"from": a.info(), "to": b.info(), "changed_fraction": round(float((d > 25).mean()), 4), "places": []}
        for _, i in areas:
            x, y, w, h, _ = st[i]
            place = {"box": [int(x * sx), int(y * sx), int(w * sx), int(h * sx)],
                     "strength": round(float(d[y:y + h, x:x + w].mean()), 1)}
            if describe and self.captioner is not None:
                g = _grow((x, y, w, h), A.shape, 0.33)
                place["before"] = self.ask_vlm(crop(A, g), "Describe this part of the image briefly.", 30)
                place["after"] = self.ask_vlm(crop(B, g), "Describe this part of the image briefly.", 30)
            out["places"].append(place)
        return out

    # -- tracking on request --------------------------------------------------------------
    def track(self, description: str, timeout: float = 10.0) -> dict:
        """Find `description` in the frame now being watched and follow it."""
        if self.done.is_set():
            return {"error": "the watch has ended"}
        ev, out = threading.Event(), {}
        self._pending_track.append((description, ev, out))
        ev.wait(timeout)
        return out or {"error": "no frame arrived in time"}

    def _serve_track_requests(self, t, rgb):
        while self._pending_track:
            description, ev, out = self._pending_track.pop(0)
            boxes = proposals(rgb.shape, self.gate.regions_last)
            embs = self.encoder.images([crop(rgb, b) for b in boxes])
            self.stats.crops_encoded += len(boxes)
            q = self.encoder.text(description)
            sims = embs @ q
            i = int(sims.argmax())
            tr = Track(1000 + len(self.targets), description, boxes[i], t, t, path=[(t, boxes[i])])
            self.targets[tr.id] = TargetTracker(tr, rgb)
            out.update({"track": tr.id, "t": round(t, 2), "box": list(boxes[i]), "score": round(float(sims[i]), 3)})
            ev.set()

    # -- reading -------------------------------------------------------------------------
    def status(self) -> dict:
        tiles = self.s.grid[0] * self.s.grid[1]
        return {"id": self.id, "source": self.source, "info": self.info, "running": not self.done.is_set(),
                "goals": [g.describe() for g in self.attention.goals.values()], "events": len(self.events),
                "stats": self.stats.info(tiles), "memory": self.memory.stats(),
                "tracks": [tt.track.summary() for tt in self.targets.values()]}

    def frame_at(self, t: float | None) -> tuple[float, np.ndarray] | None:
        if t is None and self._last_rgb is not None:
            return self._last_t, self._last_rgb
        if t is not None and self.info.get("kind") == "file":  # a file: the exact frame, full size
            from .sources import read_at
            img = read_at(self.source, t)
            if img is not None:
                return t, img
        # Live: the recorded frame nearest t (every analysed frame keeps a picture), else a keyframe.
        with self.moments.lock:
            pictured = [m for m in self.moments.items if m.jpeg]
        if pictured:
            target = t if t is not None else pictured[-1].t
            m = min(pictured, key=lambda m: abs(m.t - target))
            return m.t, decode_jpeg(m.jpeg)
        kf = self.memory.nearest(t if t is not None else 1e18)
        return (kf.t, decode_jpeg(kf.jpeg)) if kf else None


def _iou(a, b):
    from .gate import iou
    return iou(a, b)


def _inside(a: Box, b: Box) -> bool:
    return a[0] >= b[0] and a[1] >= b[1] and a[0] + a[2] <= b[0] + b[2] and a[1] + a[3] <= b[1] + b[3]


def _grow(box: Box, shape, min_frac: float = 0.33) -> Box:
    """A square-ish crop round the box, at least min_frac of the frame's height, inside the frame."""
    H, W = shape[:2]
    x, y, w, h = box
    side = int(min(H, W) * min_frac)
    nw, nh = min(W, max(w, side)), min(H, max(h, side))
    cx, cy = x + w // 2, y + h // 2
    x0, y0 = min(max(0, cx - nw // 2), W - nw), min(max(0, cy - nh // 2), H - nh)
    return (max(0, x0), max(0, y0), nw, nh)
