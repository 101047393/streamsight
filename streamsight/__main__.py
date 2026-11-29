"""The four tools on the command line, for whoever cannot reach the MCP server:

  python -m streamsight serve
  python -m streamsight timeline <video> [--fps 10]
  python -m streamsight contact  <video> --out sheet.jpg [--k 12] [--kind moments|changes] [--start s --end s]
  python -m streamsight frame    <video> --t 2.5 --out f.jpg [--box x,y,w,h] [--width 960]
"""
import argparse
import json
import sys
from pathlib import Path


def main(argv=None):
    ap = argparse.ArgumentParser(prog="streamsight")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("serve")
    for name in ("timeline", "contact", "frame", "ask", "expect"):
        p = sub.add_parser(name)
        p.add_argument("source")
        p.add_argument("--fps", type=float, default=10.0)
        if name in ("contact", "frame"):
            p.add_argument("--out", required=True)
        if name in ("ask", "expect"):
            p.add_argument("text", help="the question, or the condition")
            p.add_argument("--t", type=float)
            p.add_argument("--start", type=float)
            p.add_argument("--end", type=float)
    sub.choices["timeline"].add_argument("--said", action="store_true", help="add each event said in words")
    c = sub.choices["contact"]
    c.add_argument("--k", type=int, default=12)
    c.add_argument("--kind", default="moments", choices=["moments", "changes", "odd"])
    c.add_argument("--start", type=float)
    c.add_argument("--end", type=float)
    c.add_argument("--no-zoom", action="store_true")
    f = sub.choices["frame"]
    f.add_argument("--t", type=float)
    f.add_argument("--tile", type=int, help="tile #n of the contact sheet made with the same --k (default 12)")
    f.add_argument("--k", type=int, default=12)
    f.add_argument("--box")
    f.add_argument("--width", type=int, help="shrink to this width (default: the video's own size)")
    a = ap.parse_args(argv)

    if a.cmd == "serve":
        from .server import main as serve
        serve()
        return 0
    from . import core
    if a.cmd == "frame" and a.tile is not None:  # the tile of a sheet: make the sheet's picks again
        w = core.start(a.source, a.fps)
        w.done.wait()
        core.contact(w, a.k)
        data = core.frame(w, None, None, a.width, a.tile)
        if data is None:
            print(f"no tile {a.tile}", file=sys.stderr)
            return 1
        Path(a.out).write_bytes(data)
        print(a.out)
        return 0
    if a.cmd == "frame" and a.t is None:
        print("frame needs --t or --tile", file=sys.stderr)
        return 2
    if a.cmd == "frame":  # an exact frame needs no watching
        from .engine import Watcher
        w = Watcher.__new__(Watcher)
        w.source, w._last_rgb = a.source, None
        from .sources import probe
        w.info, w.memory = probe(a.source), None
        box = tuple(int(v) for v in a.box.split(",")) if a.box else None
        data = core.frame(w, a.t, box, a.width)
        if data is None:
            print("no frame there", file=sys.stderr)
            return 1
        Path(a.out).write_bytes(data)
        print(a.out)
        return 0
    w = core.start(a.source, a.fps)
    w.done.wait()
    if a.cmd in ("ask", "expect"):
        fn = core.ask if a.cmd == "ask" else core.expect
        json.dump(fn(w, a.text, a.t, a.start, a.end), sys.stdout, indent=1, ensure_ascii=False)
        print()
        return 0
    if a.cmd == "timeline":
        json.dump(core.timeline(w, said=a.said), sys.stdout, indent=1, ensure_ascii=False)
        print()
        return 0
    data = core.contact(w, a.k, a.kind, a.start, a.end, not a.no_zoom)
    if data is None:
        print("nothing to show", file=sys.stderr)
        return 1
    Path(a.out).write_bytes(data)
    print(a.out)
    return 0


if __name__ == "__main__":
    sys.exit(main())
