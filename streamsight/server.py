"""The MCP server: four tools that turn a video into what Claude reads well (see core.py)."""
from __future__ import annotations

import threading
import uuid

from mcp.server.fastmcp import FastMCP, Image

from . import core

mcp = FastMCP("streamsight", instructions=(
    "Watches video for you so you need not look at every frame. `watch` a file, stream URL, folder of "
    "frames, or a web page (\"browser:<url>\", which `act` then drives; \"browser-cdp:<url>\" to watch a "
    "browser you already run with remote debugging); `timeline` reads it as text (motion over time as digits, where and when the picture changed); "
    "`contact` is one picture of the moments worth seeing; `frame` is the exact frame at a time, or a box of "
    "it, full size. Times are seconds into the video; boxes are x, y, w, h in the video's pixels. "
    "`ask` and `expect` answer questions about it in words, so that you need not look at all; look only "
    "when they say they cannot tell, or for judgements of taste."))

_watches = {}
_lock = threading.Lock()


def _get(watch_id: str):
    if watch_id not in _watches:
        raise ValueError(f"no watch {watch_id}; have {list(_watches)}")
    return _watches[watch_id]


@mcp.tool()
def watch(source: str, fps: float = 10.0, start: float = 0.0, wait: float = 120.0) -> dict:
    """Start watching a video file, stream URL, camera index, folder of frames, or a web page
    ("browser:<url>", driven with `act`; "browser-cdp:<url>" attaches to a running browser), sampling
    `fps` frames a second. For a file, waits up to `wait` seconds for it to be read through; for a live
    source, until its first frame. Then returns its timeline."""
    import time as _time
    wid = uuid.uuid4().hex[:8]
    w = core.start(source, fps, start, wid)
    with _lock:
        _watches[wid] = w
    if w.info.get("kind") in ("file", "images"):
        w.done.wait(wait)
    else:
        end = _time.monotonic() + min(wait, 60.0)
        while w.stats.frames_read == 0 and not w.done.is_set() and _time.monotonic() < end:
            _time.sleep(0.1)
    return {"watch_id": wid, **core.timeline(w)}


@mcp.tool()
def timeline(watch_id: str, start: float | None = None, end: float | None = None, said: bool = False) -> dict:
    """The video as text: `activity.motion` is its motion over time as digits 0-9 (one per `step` seconds),
    `activity.peaks` its fastest moments, `changes` where (box) and when (t to until) the picture changed,
    `odd` where the motion stops being continuous (a pop, a jump, a flicker; files only), `cuts` scene
    changes. `still`: spans where nothing moved (a frozen picture or a held pose); `subject_fraction`:
    how much of the frame the action takes up (small: details will be hard to see). said=True adds `events`: each measured change, break and cut with its exact time and a
    sentence saying what changed (from its before and after frames; needs the vision model): the video
    told in words, with times that are measured, not guessed. Read this first; look only where it points."""
    return core.timeline(_get(watch_id), start, end, said)


@mcp.tool()
def contact(watch_id: str, k: int = 12, kind: str = "moments", start: float | None = None,
            end: float | None = None, zoom: bool = True) -> Image:
    """One picture of the video. kind="moments": the k frames worth seeing, in time order, each labelled
    with its time and why it was picked (peak: the most motion; jump: motion changed suddenly; even: cover).
    kind="changes": each place that changed, before | after, outlined. kind="odd": each of the most odd
    moments (timeline's `odd`) as a strip of consecutive frames round it. zoom (default): the tiles show only
    the part of the frame where the action is (`subject` in the timeline); the header maps tile pixels back
    to video pixels for `frame`'s box."""
    data = core.contact(_get(watch_id), k, kind, start, end, zoom)
    if data is None:
        raise ValueError("nothing to show yet")
    return Image(data=data, format="jpeg")


@mcp.tool()
def frame(watch_id: str, t: float | None = None, x: int | None = None, y: int | None = None,
          w: int | None = None, h: int | None = None, width: int | None = None, tile: int | None = None) -> Image:
    """The exact frame at time t (the latest if omitted), optionally only the box x, y, w, h, at the video's
    own size unless `width` asks for smaller. tile=n: the frame of tile #n of the last contact sheet, cut
    as that sheet was, at full size (no coordinates to work out)."""
    box = (x, y, w, h) if None not in (x, y, w, h) else None
    data = core.frame(_get(watch_id), t, box, width, tile)
    if data is None:
        raise ValueError("no frame there")
    return Image(data=data, format="jpeg")


@mcp.tool()
def ask(watch_id: str, question: str, t: float | None = None, start: float | None = None,
        end: float | None = None) -> dict:
    """A question about the video, answered in words, so you need not look: "is there an error on
    screen?", "what does the dialog say?", "did the character reach the menu?". At time t, over
    [start, end], or (if neither) the last few seconds of a live source / the whole of a file. The
    answer names the frames it used and the text read off them; it says so when it cannot tell."""
    return core.ask(_get(watch_id), question, t, start, end)


@mcp.tool()
def expect(watch_id: str, condition: str | None = None, t: float | None = None, start: float | None = None,
           end: float | None = None, timeout: float = 0.0, test: str | None = None, region: str = "whole",
           since: float | None = None, reference: str | None = None) -> dict:
    """Whether something holds: true / false / "unclear", with evidence.

    Measured, no model (give `test`): on `region` ("text:Save", "css:#save" on a web page, "x,y,w,h",
    "center", "top", "bottom", "left", "right", "whole"), test one of greyed, content, blank, moving,
    still, changed, unchanged (against `since`), like (a `reference` picture file), overlay (the page
    darkened round the region); on a web page also disabled, enabled, visible, hidden, read from the page
    itself. The answer carries the numbers it was decided on.

    In words (give `condition`): judged by the vision model from chosen frames; text in quotes ('a message
    saying "Saved"') is also checked by reading the frames, and alone needs no model.

    With timeout on a live source, waits until it holds or the time is up."""
    w = _get(watch_id)
    if test:
        return core.expect_measured(w, test, region, t, since, reference, start, end, timeout)
    if not condition:
        return {"holds": "unclear", "why": "give a condition (in words) or a test (measured)"}
    return core.expect(w, condition, t, start, end, timeout)


@mcp.tool()
def act(watch_id: str, action: str, target: str | None = None, text: str | None = None) -> dict:
    """Drive the page of a watch started on "browser:<url>". action: goto (target: url), click (target:
    visible text, or a CSS selector), fill (target: field label or CSS selector, text: what to type), press
    (target: a key such as "Enter"), scroll (target: pixels, default 600). Returns the time it was done:
    then `expect(watch_id, condition, start=<that time>, timeout=10)` waits for the result, with no screenshot."""
    return core.act(_get(watch_id), action, target, text)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
