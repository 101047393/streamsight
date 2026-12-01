"""The four things streamsight gives Claude, shared by the MCP server and the command line.

  watch     start perceiving a video (file, stream URL, camera index, folder of frames)
  timeline  the video as text: its motion over time, where and when the picture changed, cuts
  contact   one picture: the moments worth seeing (motion peaks, jumps, even cover), or each change before | after
  frame     the exact frame at a time, optionally a box of it, at full size
  ask       a question about the video, answered in words (OCR + a vision model): no picture for Claude
  expect    whether a condition holds (or, live, wait until it does), with evidence in words

The first four do not judge what they see. ask and expect do, through a vision model checked against
the text read off the frames; where the two disagree they say they cannot tell.
"""
from __future__ import annotations

import os

import numpy as np

from .engine import Settings, Watcher
from .memory import encode_jpeg
from .models import default_encoder


def start(source: str, fps: float = 10.0, start_t: float = 0.0, wid: str = "w") -> Watcher:
    semantic = os.environ.get("STREAMSIGHT_ENCODER") == "clip"
    enc = default_encoder("clip" if semantic else "hash")
    s = Settings(fps=fps, start=start_t, caption=False, verify=False, segment_max=1e9)
    return Watcher(wid, source, enc, None, [], s).start()


def odd(w: Watcher) -> list[dict]:
    """The moments where the motion stops being continuous (continuity.py), for a file; cached."""
    if w.info.get("kind") not in ("file", "images"):  # live: what the watcher measured as it played
        evs = [{"t": e["t"], "kind": e["odd_kind"], "score": e["score"], "box": e["box"], "wide": False}
               for e in w.events if e["kind"] == "odd"]
        return sorted(evs, key=lambda o: -o["score"])
    if getattr(w, "_odd", None) is None:
        if w.info.get("kind") != "file" or not w.done.is_set():
            return []
        from .continuity import analyse
        fps = min(60.0, w.info.get("fps") or 30.0)
        subject = w.moments.subject()
        found = analyse(w.source, fps=fps, region=subject)["odd"]
        W, H = (w.info.get("size") or [1, 1])
        frame_area = W * H
        for o in found:
            x, y, bw, bh = o["box"]
            # A break over most of the frame is usually an effect (smoke, a flash), one on the subject a defect.
            o["wide"] = bw * bh > 0.35 * (subject[2] * subject[3] if subject else frame_area)
        w._odd = sorted(found, key=lambda o: (o["wide"], -o["score"]))
    return w._odd


def timeline(w: Watcher, start: float | None = None, end: float | None = None, said: bool = False) -> dict:
    def inside(t):
        return (start is None or t >= start) and (end is None or t <= end)

    changes = [{"t": e["t"], "until": e.get("until", e["t"]), "box": e["box"]}
               for e in w.events if e["kind"] == "change" and inside(e["t"])]
    cuts = [e["t"] for e in w.events if e["kind"] == "scene_cut" and inside(e["t"])]
    errors = [e["text"] for e in w.events if e["kind"] == "error"]
    st = w.stats
    return {"source": w.info, "running": not w.done.is_set(), "seen_to": round(st.video_t, 2),
            "frames_analysed": st.frames_read, "frames_unchanged": st.frames_gated,
            "activity": w.moments.profile(), "subject": w.moments.subject(),
            "subject_fraction": _subject_fraction(w),
            "still": w.moments.still(),
            "odd": [o for o in odd(w) if inside(o["t"])],
            "odd_are": "moments the motion stops being continuous: jerk (motion jumps) or appearance (the picture "
                       "changes in a way its motion does not explain); score = spreads above this film's usual",
            "cuts": cuts, "changes": changes[:60],
            "changes_total": len(changes), "errors": errors,
            "boxes_are": "x, y, w, h in the video's own pixels",
            **({"events": describe(w, start, end)} if said else {})}


def _subject_fraction(w: Watcher):
    """How much of the frame the action takes up: small numbers mean details will be hard to see."""
    b, size = w.moments.subject(), w.info.get("size")
    if not b or not size:
        return None
    return round(b[2] * b[3] / (size[0] * size[1]), 3)


def contact(w: Watcher, k: int = 12, kind: str = "moments", start=None, end=None, zoom: bool = True) -> bytes | None:
    if kind == "odd":  # each odd moment as a strip of consecutive frames round it, most odd first
        import cv2
        from .continuity import strip
        fps = min(60.0, w.info.get("fps") or 30.0)
        rows = []
        for o in odd(w)[: min(k, 4)]:
            s = strip(w.source, o["t"], tuple(o["box"]), n=6, fps=fps)
            if s is not None:
                head = np.zeros((22, s.shape[1], 3), np.uint8)
                cv2.putText(head, f"{o['kind']} at {o['t']:.3f}s, score {o['score']}, box {o['box']}", (6, 16),
                            cv2.FONT_HERSHEY_SIMPLEX, 0.5, (230, 230, 230), 1)
                rows.append(np.vstack([head, s]))
        if not rows:
            return None
        wmax = max(r.shape[1] for r in rows)
        img = np.vstack([np.pad(r, ((0, 4), (0, wmax - r.shape[1]), (0, 0))) for r in rows])
        return encode_jpeg(img, img.shape[1], 85)
    if kind == "changes":
        img = w.contact_sheet(k)
    else:
        full = None
        if zoom and w.info.get("kind") == "file":  # zoomed tiles cut from the full-size frames, not thumbnails
            full = {}
            for m, _ in w.moments.pick(k, start, end):
                f = w.frame_at(m.t)
                if f is not None:
                    full[m.t] = f[1]
        img = w.moments.sheet(k, start=start, end=end, zoom=zoom, full=full)
    return None if img is None else encode_jpeg(img, img.shape[1], 85)


def frame(w: Watcher, t: float | None = None, box: tuple[int, int, int, int] | None = None,
          width: int | None = None, tile: int | None = None) -> bytes | None:
    if tile is not None:  # a tile of the last contact sheet: its time, cut as the sheet was
        sheet = getattr(w.moments, "last_sheet", [])
        if not 1 <= tile <= len(sheet):
            return None
        t, sbox = sheet[tile - 1]
        box = box or sbox
    f = w.frame_at(t)
    if f is None:
        return None
    rgb = f[1]
    if box is not None:
        full = (w.info.get("size") or [rgb.shape[1]])[0]
        s = rgb.shape[1] / full
        x, y, bw, bh = box
        rgb = rgb[int(y * s):int((y + bh) * s), int(x * s):int((x + bw) * s)]
        if rgb.size == 0:
            return None
    return encode_jpeg(np.ascontiguousarray(rgb), width or rgb.shape[1], 88)  # native size unless asked


# -- the video as measured events, each said in words ---------------------------------------
def measured(w: Watcher, start=None, end=None, gap: float = 0.25) -> list[dict]:
    """Every change, continuity break and cut, with its exact time and place, those that start within
    `gap` seconds of each other made one event. The times are measured, never a model's."""
    def inside(x):
        return (start is None or x >= start) and (end is None or x <= end)

    raw = []
    for e in w.events:
        if e["kind"] == "change" and inside(e["t"]):
            raw.append({"t": e["t"], "until": e.get("until", e["t"]), "kind": "change", "box": e["box"], "seq": e["seq"]})
        elif e["kind"] == "scene_cut" and inside(e["t"]):
            raw.append({"t": e["t"], "until": e["t"], "kind": "cut", "box": None})
    for o in odd(w):
        if inside(o["t"]):
            raw.append({"t": o["t"], "until": o["t"], "kind": o["kind"], "box": o["box"]})
    raw.sort(key=lambda r: r["t"])
    groups: list[dict] = []
    for r in raw:
        g = groups[-1] if groups else None
        if g is not None and r["t"] - g["t"] <= gap:
            g["until"] = max(g["until"], r["until"])
            g["kinds"].add(r["kind"])
            if r["box"]:
                g["boxes"].append(r["box"])
            if "seq" in r:
                g["seqs"].append(r["seq"])
        else:
            groups.append({"t": r["t"], "until": r["until"], "kinds": {r["kind"]}, "boxes": [r["box"]] if r["box"] else [],
                           "seqs": [r["seq"]] if "seq" in r else []})
    return groups


def _ends(w: Watcher, g: dict):
    """The frames just before an event began and just after it ended: neighbours, so that one event's
    pair never takes in another's."""
    step = 1.0 / (w.info.get("fps") or 30.0)
    # A change is found by the sampled gate (up to one sample late); a break is measured frame by frame.
    lead = max(step, 1.0 / w.s.fps) if "change" in g["kinds"] else step
    before_t = max(0.0, g["t"] - lead)
    after_t = g["until"] + (step if g["until"] == g["t"] else 0.0)
    return _frames_for(w, [before_t, after_t])


def _zoom(rgb, boxes, min_frac: float = 0.3):
    """The part of the frame round the boxes, grown to at least min_frac of its height."""
    H, W = rgb.shape[:2]
    x0 = min(b[0] for b in boxes); y0 = min(b[1] for b in boxes)
    x1 = max(b[0] + b[2] for b in boxes); y1 = max(b[1] + b[3] for b in boxes)
    side = int(max(x1 - x0, y1 - y0, H * min_frac) * 1.4)
    cx, cy = (x0 + x1) // 2, (y0 + y1) // 2
    ax = int(min(max(0, cx - side // 2), max(0, W - side)))
    ay = int(min(max(0, cy - side // 2), max(0, H - side)))
    return rgb[ay:ay + side, ax:ax + side], (ax, ay, min(side, W - ax), min(side, H - ay))


NOTHING = __import__("re").compile(r"^\W*no (visible|meaningful|noticeable)? ?change", 2)


def describe(w: Watcher, start=None, end=None, limit: int = 24) -> list[dict]:
    """The measured events, each with a sentence saying what changed, from its before and after frames.
    Cached: an event is described once."""
    from .brain import VLMUnavailable, ask_model
    cache = w.__dict__.setdefault("_said", {})
    out = []
    for g in measured(w, start, end)[:limit]:
        key = round(g["t"], 3)
        ev = {"t": round(g["t"], 3), "until": round(g["until"], 3), "kinds": sorted(g["kinds"]), "boxes": g["boxes"][:4]}
        if key not in cache:
            frames = _ends(w, g)
            if len(frames) == 2:
                where = "; ".join(f"x={b[0]} y={b[1]} w={b[2]} h={b[3]}" for b in g["boxes"][:4]) or "the whole frame"
                H, W = frames[0][1].shape[:2]
                boxes = g["boxes"][:4]
                if boxes and sum(b[2] * b[3] for b in boxes) < 0.25 * W * H:  # small: show it close as well
                    (zb, area), (za, _) = _zoom(frames[0][1], boxes), _zoom(frames[1][1], boxes)
                    frames = frames + [(frames[0][0], zb, []), (frames[1][0], za, [])]
                    where += f" (the last two images are that place close up, before and after: x={area[0]} y={area[1]} w={area[2]} h={area[3]})"
                prompt = (f"These two frames show the same view, before ({frames[0][0]:.2f} s) and after ({frames[1][0]:.2f} s) "
                          f"something changed, in: {where}. In one short sentence, say what changed there: what appeared, "
                          "disappeared, moved, or changed shape or look. Quote any text that appeared or disappeared. "
                          "If nothing meaningful changed, say: no visible change.")
                try:
                    cache[key], _ = ask_model(frames, prompt, max_tokens=80)
                except VLMUnavailable as e:
                    ev["what"] = None
                    ev["error"] = str(e)
                    out.append(ev)
                    continue
        what = cache.get(key)
        if what and NOTHING.search(what):
            continue  # measured, but nothing anyone would call a change: not part of the story
        ev["what"] = what
        out.append(ev)
    return out


# -- answers in words ------------------------------------------------------------------------
NEGATION = __import__("re").compile(r"\b(no|not|never|without|gone|disappear\w*|hidden|absent)\b", 2)


def _times_for(w: Watcher, t, start, end, k: int) -> list[float]:
    if t is not None:
        return [float(t)]
    if start is None and end is None and not w.done.is_set():  # live: the last few seconds
        start = max(0.0, w.stats.video_t - 3.0)
    picks = [m.t for m, _ in w.moments.pick(k, start, end)]

    def inside(x):
        return (start is None or x >= start) and (end is None or x <= end)

    # What changed or broke continuity is what a question is most likely about: never leave it out.
    extra = [e["t"] for e in w.events if e["kind"] == "change" and inside(e["t"])]
    extra += [o["t"] for o in odd(w) if inside(o["t"])]
    times = []

    def add(x):
        if all(abs(x - y) > 0.08 for y in times):
            times.append(x)

    if picks:  # the ends always, so that how it began and how it ended are both seen
        add(picks[0])
        add(picks[-1])
    for x in sorted(set(extra)):  # then each change and break, keeping a few places for cover
        if len(times) < k - 2:
            add(x)
    for x in picks:
        if len(times) < k:
            add(x)
    return sorted(times)


def _frames_for(w: Watcher, times: list[float]):
    from .brain import read_text
    from .memory import decode_jpeg
    cache = w.__dict__.setdefault("_ocr", {})
    out = []
    for t in times:
        f = w.frame_at(t)
        if f is None:  # not a file: the nearest recorded picture
            m = min((m for m in w.moments.items if m.jpeg), key=lambda m: abs(m.t - t), default=None)
            if m is None:
                continue
            f = (m.t, decode_jpeg(m.jpeg))
        key = round(f[0], 3)
        if key not in cache:
            cache[key] = read_text(f[1])
        out.append((f[0], f[1], cache[key]))
    return out


def ask(w: Watcher, question: str, t=None, start=None, end=None, k: int = 8) -> dict:
    from .brain import VLMUnavailable, ask_model
    frames = _frames_for(w, _times_for(w, t, start, end, k))
    if not frames:
        return {"answer": None, "error": "no frames to look at yet"}
    text_read = {f"{ft:.2f}": [ln["text"] for ln in lines[:15]] for ft, _, lines in frames}
    if t is None:  # a question about a stretch of video: give it the measured events, said in words
        evs = [e for e in describe(w, start, end) if e.get("what")]
        known = ("Events measured from every frame. Their times are exact; when you say when something happened, "
                 "use these times and no others:\n" + "\n".join(
                     f"- {e['t']:.2f} s" + (f" to {e['until']:.2f} s" if e['until'] > e['t'] + 0.05 else "") + f": {e['what']}"
                     for e in evs)) if evs else facts(w, [f[0] for f in frames])
    else:
        known = facts(w, [f[0] for f in frames])
    try:
        answer, usage = ask_model(frames, (known + "\n\n" if known else "") + question)
    except VLMUnavailable as e:
        return {"answer": None, "error": str(e), "frames": [round(f[0], 2) for f in frames], "text_read": text_read}
    return {"answer": answer, "frames": [round(f[0], 2) for f in frames], "text_read": text_read,
            "cost": {"seconds": usage.get("seconds"), "prompt_tokens": usage.get("prompt_tokens")}}


def _judge(w: Watcher, condition: str, frames) -> dict:  # noqa: C901
    from .brain import VLMUnavailable, ask_model, parse_json, quoted, text_present
    prompt = (f'Condition: "{condition}". Judge it from these frames. Reply with JSON only: '
              '{"holds": true, false or "unclear", "when": the time in seconds of the first frame where it '
              'holds, or null, "evidence": "one short sentence on what you see"}')
    out = {"frames": [round(f[0], 2) for f in frames]}
    names = quoted(condition)
    if names:  # the text named in quotes, looked for independently of the model
        hits = {}
        for ft, _, lines in frames:
            found = [text_present(n, lines) for n in names]
            if all(found):
                hits[f"{ft:.2f}"] = [f["text"] for f in found]
        out["text_found"] = hits
    known = facts(w, [f[0] for f in frames])
    try:
        reply, usage = ask_model(frames, (known + "\n\n" if known else "") + prompt, max_tokens=150)
    except VLMUnavailable as e:
        if names:  # the text alone can still answer a condition that is only about text
            seen = bool(out["text_found"])
            holds = (not seen) if NEGATION.search(condition) else seen
            return {**out, "holds": holds, "confidence": "text only (no vision model)", "error": str(e)}
        return {**out, "holds": "unclear", "confidence": "none", "error": str(e)}
    j = parse_json(reply) or {}
    holds = _truth(j.get("holds", "unclear"))
    out.update({"evidence": j.get("evidence") or reply[:200], "when": j.get("when"),
                "cost": {"seconds": usage.get("seconds"), "prompt_tokens": usage.get("prompt_tokens")}})
    if names and holds != "unclear":
        seen = bool(out["text_found"])
        text_says = (not seen) if NEGATION.search(condition) else seen
        if text_says == holds:
            out["confidence"] = "model and text agree"
        else:
            out["confidence"] = "model and text disagree"
            out["model_said"] = holds
            holds = "unclear"
    else:
        out["confidence"] = "model only"
    out["holds"] = holds
    return out


def _truth(v):
    """The model's verdict as True / False / "unclear", however it spelt it."""
    if isinstance(v, bool):
        return v
    v = str(v).strip().lower().strip('."')
    if v in ("true", "yes", "holds", "1"):
        return True
    if v in ("false", "no", "does not hold", "0"):
        return False
    return "unclear"


def facts(w: Watcher, times: list[float]) -> str:
    """What the continuous perception knows about the stretch these frames come from, in words, so
    that the model, which sees only a few frames, can use it."""
    if not times:
        return ""
    a, b = min(times) - 0.3, max(times) + 0.3
    lines = []
    for o in odd(w):
        if a <= o["t"] <= b:
            lines.append(f"at {o['t']:.3f} s the motion stops being continuous ({o['kind']}: "
                         f"{'the motion jumps' if o['kind'] == 'jerk' else 'the picture changes in a way its motion does not explain'}), "
                         f"in the box x={o['box'][0]} y={o['box'][1]} w={o['box'][2]} h={o['box'][3]}")
    for e in w.events:
        if e["kind"] == "change" and a <= e["t"] <= b:
            lines.append(f"from {e['t']:.2f} s to {e.get('until', e['t']):.2f} s the picture changes in the box {e['box']}")
        if e["kind"] == "scene_cut" and a <= e["t"] <= b:
            lines.append(f"at {e['t']:.2f} s the scene cuts")
    return ("Measured from every frame (not only those shown): " + "; ".join(lines[:12]) + ".") if lines else ""


def expect(w: Watcher, condition: str, t=None, start=None, end=None, timeout: float = 0.0, k: int = 8) -> dict:
    """Whether `condition` holds at t / over [start, end] / now. With timeout on a live source, keeps
    looking at each new change until it holds or the time is up."""
    import time as _time
    deadline = _time.monotonic() + timeout
    while True:
        res = _judge(w, condition, _frames_for(w, _times_for(w, t, start, end, k)))
        if res.get("holds") is True or timeout <= 0 or w.done.is_set() or _time.monotonic() >= deadline:
            res["waited"] = round(max(0.0, timeout - max(0.0, deadline - _time.monotonic())), 1) if timeout else 0
            return res
        seen = len(w.events)
        w.wait(seen, min(5.0, max(0.1, deadline - _time.monotonic())), {"change", "scene_cut", "ended"})
        t, start, end = None, max(0.0, w.stats.video_t - 2.0), None


# -- acting on a watched web page -----------------------------------------------------------
def act(w: Watcher, action: str, target: str | None = None, text: str | None = None) -> dict:
    """Drive the page of a browser: source (goto, click, fill, press, scroll). Returns when done, with the
    time it happened, so that `expect(..., start=that time, timeout=...)` can wait for what follows."""
    from .browser import session
    b = session(w.source)
    if b is None:
        return {"ok": False, "error": "this watch is not a browser: source"}
    return b.act(action, target, text)


# -- judgements by measurement, no model -----------------------------------------------------
DOM_TESTS = ("disabled", "enabled", "visible", "hidden")


def _frame_rgb(w: Watcher, t):
    f = w.frame_at(t)
    return f if f is not None else None


def _region(w: Watcher, region: str, rgb):
    """The box `region` names in this frame, and how it was found."""
    from .brain import read_text, text_present
    from .pixels import grow_to_control, named_box
    if region.startswith("css:") or (region.startswith("text:") and _is_browser(w)):
        info = act(w, "inspect", region if region.startswith("css:") else region[5:])
        if info.get("found"):
            return tuple(info["box"]), "page", info
        if region.startswith("css:"):
            return None, "page", info
    if region.startswith("text:"):
        hit = text_present(region[5:], read_text(rgb))
        if hit is None:
            return None, "text", None
        return grow_to_control(rgb, hit["box"]), "text", hit
    box = named_box(region, rgb.shape)
    return box, "named", None


def _is_browser(w: Watcher) -> bool:
    return w.source.startswith(("browser:", "browser-cdp:"))


def check(w: Watcher, test: str, region: str = "whole", t=None, since=None, reference: str | None = None,
          start=None, end=None) -> dict:
    """One measured judgement of `test` on `region` (see pixels.py), at t (or now / the end)."""
    import cv2
    from .pixels import TESTS, crop, judge
    if test in DOM_TESTS:  # a page can say this itself, exactly
        if not _is_browser(w):
            return {"holds": "unclear", "why": f"{test!r} is read from a web page; use a pixel test here"}
        target = region[5:] if region.startswith("text:") else region
        info = act(w, "inspect", target)
        if not info.get("found"):
            holds = test == "hidden"
            return {"holds": holds, "confidence": "read from the page", "page": info}
        val = {"disabled": info["disabled"], "enabled": not info["disabled"],
               "visible": info["visible"], "hidden": not info["visible"]}[test]
        return {"holds": val, "confidence": "read from the page", "page": info}
    if test not in TESTS:
        return {"holds": "unclear", "why": f"unknown test {test!r}: one of {', '.join(TESTS + DOM_TESTS)}"}
    now_t = t if t is not None else (end if end is not None else w.stats.video_t)
    f = _frame_rgb(w, now_t)
    if f is None:
        return {"holds": "unclear", "why": "no frame yet"}
    now_t, now_rgb = f
    box, how, found = _region(w, region, now_rgb)
    if box is None:
        return {"holds": "unclear", "why": f"could not find the region {region!r} in the frame at {now_t:.2f} s",
                "t": round(now_t, 2)}
    out = {"t": round(now_t, 2), "region": list(box), "found_by": how, "confidence": "measured"}
    before_rgb = None
    base_t = since if since is not None else start
    if base_t is None and w.moments.items:
        base_t = w.moments.items[0].t
    if test in ("greyed", "changed", "unchanged", "overlay", "stopped") and base_t is not None:
        fb = _frame_rgb(w, base_t)
        if fb is not None:
            out["since"] = round(fb[0], 2)
            before_rgb = fb[1]
    frames = None
    if test in ("moving", "still", "stopped"):
        fps = min(w.info.get("fps") or w.s.fps, 15.0)
        if test == "stopped" and base_t is not None:  # the whole span since `since`, to see it move once
            n = max(4, min(60, int((now_t - base_t) * fps) + 1))
            times = list(np.linspace(base_t, now_t, n))
        else:  # the region over the half second before now
            times = [now_t - i / fps for i in range(8)][::-1]
        frames, seen = [], set()
        for tt in times:
            fr = _frame_rgb(w, tt) if tt >= 0 else None
            if fr is not None and round(fr[0], 3) not in seen:  # live frames are recorded ones: no repeats
                seen.add(round(fr[0], 3))
                frames.append(crop(fr[1], box))
    ref = None
    if test == "like" and reference:
        img = cv2.imread(reference)
        ref = cv2.cvtColor(img, cv2.COLOR_BGR2RGB) if img is not None else None
    res = judge(test, crop(now_rgb, box), crop(before_rgb, box) if before_rgb is not None else None, frames,
                ref, now_rgb, before_rgb, box)
    return {**out, **res}


def expect_measured(w: Watcher, test: str, region: str = "whole", t=None, since=None, reference=None,
                    start=None, end=None, timeout: float = 0.0) -> dict:
    """check(), and on a live source with timeout, again at each new frame until it holds or time is up."""
    import time as _time
    deadline = _time.monotonic() + timeout
    while True:
        res = check(w, test, region, t, since, reference, start, end)
        if res.get("holds") is True or timeout <= 0 or w.done.is_set() or _time.monotonic() >= deadline:
            return res
        _time.sleep(0.2)
