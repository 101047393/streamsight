import json
import os
import subprocess
import sys

import pytest

from conftest import have_models
from streamsight.attention import Goal
from streamsight.engine import Settings, Watcher
from streamsight.models import HashEncoder


def test_watch_synthetic_video(video):
    w = Watcher("t", video, HashEncoder(), None, [], Settings(fps=4)).start()
    assert w.done.wait(60)
    kinds = [e["kind"] for e in w.events]
    assert kinds[0] == "started" and kinds[-1] == "ended" and "error" not in kinds
    cuts = [e["t"] for e in w.events if e["kind"] == "scene_cut"]
    assert len(cuts) == 1 and 11.9 <= cuts[0] <= 12.5
    appeared = [e["t"] for e in w.events if e["kind"] == "object_appeared"]
    assert appeared and 5 <= appeared[0] < 6.5
    st = w.status()["stats"]
    assert st["frames_skipped_unchanged"] >= 25  # 0-5 s and 16-20 s are still
    assert int(st["encode_saving"].rstrip("%")) >= 70
    assert len(w.memory.segments) >= 2


def test_mcp_server_over_stdio(video):
    """The real thing: a client starts the server as Claude Code would, and calls its four tools."""
    import anyio
    from mcp import ClientSession, StdioServerParameters
    from mcp.client.stdio import stdio_client

    async def go():
        params = StdioServerParameters(command=sys.executable, args=["-m", "streamsight", "serve"], env=dict(os.environ))
        async with stdio_client(params) as (r, wr), ClientSession(r, wr) as s:
            await s.initialize()
            names = {t.name for t in (await s.list_tools()).tools}
            assert names == {"watch", "timeline", "contact", "frame", "ask", "expect", "act"}
            tl = json.loads((await s.call_tool("watch", {"source": video, "fps": 4})).content[0].text)
            assert not tl["running"] and tl["cuts"] and 11.9 <= tl["cuts"][0] <= 12.5
            act = tl["activity"]
            assert len(act["motion"]) == 40 and any(5 <= p < 12 for p in act["peaks"])
            assert all(c["t"] >= 5 for c in tl["changes"])  # nothing changes in the still first 5 s
            for args in ({"kind": "moments"}, {"kind": "changes"}):
                img = (await s.call_tool("contact", {"watch_id": tl["watch_id"], **args})).content[0]
                assert img.type == "image" and img.mimeType == "image/jpeg"
            img = (await s.call_tool("frame", {"watch_id": tl["watch_id"], "t": 8.0, "x": 0, "y": 200, "w": 640, "h": 160})).content[0]
            assert img.type == "image"

    anyio.run(go)


def test_moments_pick_the_action(video):
    w = Watcher("p", video, HashEncoder(), None, [], Settings(fps=10)).start()
    assert w.done.wait(60)
    picks = w.moments.pick(12)
    assert len(picks) == 12
    peaks = [m.t for m, why in picks if why == "peak"]
    assert peaks and all(5 <= t < 16.5 for t in peaks)  # the ball and the box move; the rest is still
    assert picks[0][0].t < 1 and picks[-1][0].t > 19  # and the ends are covered


@pytest.mark.models
@pytest.mark.skipif(not have_models(), reason="model weights not downloaded")
def test_real_models_find_the_ball(video):
    from streamsight.models import default_captioner, default_encoder
    goals = [Goal("g1", "a red ball"), Goal("g2", "a white square")]
    w = Watcher("m", video, default_encoder("clip"), default_captioner(), goals, Settings(fps=4)).start()
    assert w.done.wait(600)
    hits = [e for e in w.events if e["kind"] == "goal" and e.get("verified")]
    by = {g: [e["t"] for e in hits if e["goal"] == g] for g in ("g1", "g2")}
    print(json.dumps([e for e in w.events if e["kind"] in ("goal", "goal_rejected", "segment")], indent=1, default=str))
    assert by["g1"] and all(5 <= t < 12.2 for t in by["g1"]), by
    assert by["g2"] and all(t >= 12 for t in by["g2"]), by
    assert all(s.caption for s in w.memory.segments)
