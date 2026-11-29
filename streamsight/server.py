"""The MCP server: four tools that turn a video into what Claude reads well (see core.py)."""
from __future__ import annotations

import threading
import uuid

from mcp.server.fastmcp import FastMCP, Image

from . import core

mcp = FastMCP("streamsight", instructions=(
    "Watches video for you so you need not look at every frame. `watch` a file, stream URL or folder of "
    "frames; `timeline` reads it as text (motion over time as digits, where and when the picture changed); "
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
    """Start watching a video file, stream URL, camera index or folder of frames, sampling `fps` frames a
    second. For a file, waits up to `wait` seconds for it to be read through, then returns its timeline."""
    wid = uuid.uuid4().hex[:8]
    w = core.start(source, fps, start, wid)
    with _lock:
        _watches[wid] = w
    if w.info.get("kind") in ("file", "images"):
        w.done.wait(wait)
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
def expect(watch_id: str, condition: str, t: float | None = None, start: float | None = None,
           end: float | None = None, timeout: float = 0.0) -> dict:
    """Whether a condition holds: holds true / false / "unclear", when, and evidence in words. Put text
    that must be on screen in quotes ('a dialog saying "Refund complete"'): it is then also checked by
    reading the frames, and when the model and the text disagree the answer is "unclear". With timeout
    on a live source, waits until the condition holds or the time is up ("the page has loaded")."""
    return core.expect(_get(watch_id), condition, t, start, end, timeout)


def main():
    mcp.run()


if __name__ == "__main__":
    main()
