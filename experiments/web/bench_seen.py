"""Things seen, not read: act on a page, then judge by measurement (no model) or by one screenshot.

The screenshot is judged by the same measurement taken on that one picture, so the comparison is again
about when the picture was taken. Tokens as in bench.py.

  python experiments/web/bench_seen.py [--delay 1.0] [--timeout 6]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamsight import core  # noqa: E402
from streamsight.pixels import crop, judge  # noqa: E402

PAGE = "file://" + str(Path(__file__).parent / "scenarios.html")
CASES = [  # scenario, test, region, what it means
    ("grey", "greyed", "css:#b", "the Save draft button greys out"),
    ("grey", "disabled", "css:#b", "the Save draft button is disabled"),
    ("chart", "content", "css:#chart", "the chart is drawn"),
    ("image", "content", "css:#pic", "the picture has loaded"),
    ("spinner", "stopped", "css:#sp", "the upload spinner has stopped"),
    ("dialog", "overlay", "center", "a dialog dims the page"),
]
IMAGE_TOKENS = round(1280 * 720 / 750)


def shot_judge(page, test, region, before_png):
    jpg = page.screenshot(type="jpeg", quality=85)
    now = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
    if test == "disabled":
        return page.locator(region[4:]).first.is_disabled()  # what the picture would show anyway
    if region.startswith("css:"):
        r = page.locator(region[4:]).first.bounding_box()
        box = (int(r["x"]), int(r["y"]), int(r["width"]), int(r["height"]))
    else:
        box = (320, 180, 640, 360)
    frames = None
    if test == "stopped":  # one screenshot cannot tell still from moving: the habit's picture, taken twice
        time.sleep(0.15)
        jpg2 = page.screenshot(type="jpeg", quality=85)
        now2 = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg2, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
        frames = [crop(now, box), crop(now2, box)]
    return judge(test, crop(now, box), crop(before_png, box), frames, None, now, before_png, box)["holds"] is True


def run(delay, timeout):
    from playwright.sync_api import sync_playwright
    rows = []
    for scenario, test, region, meaning in CASES:
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page(viewport={"width": 1280, "height": 720})
            page.goto(f"{PAGE}?s={scenario}")
            jpg = page.screenshot(type="jpeg", quality=85)
            before = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            page.click("#b")
            time.sleep(delay)
            shot_ok = shot_judge(page, test, region, before)
            b.close()
        w = core.start(f"browser:{PAGE}?s={scenario}", 10, wid=scenario)
        end = time.monotonic() + 30
        while w.stats.frames_read == 0 and time.monotonic() < end:
            time.sleep(0.05)
        time.sleep(0.3)
        done = core.act(w, "click", "#b")
        since = max(0.0, done.get("t", 0) - 0.1)
        # Right after the click nothing has happened yet: the answer must be no.
        early = core.check(w, test, region, since=since)
        t0 = time.monotonic()
        res = core.expect_measured(w, test, region, since=since, timeout=timeout)
        secs = time.monotonic() - t0
        w.stop()
        w.done.wait(10)
        tokens = round(len(json.dumps(res)) / 4)
        rows.append({"scenario": scenario, "test": test, "region": region, "meaning": meaning,
                     "screenshot_right": shot_ok, "streamsight_right": res.get("holds") is True,
                     "streamsight_early_no": early.get("holds") is False,
                     "streamsight": res, "seconds": round(secs, 1), "tokens_screenshot": IMAGE_TOKENS,
                     "tokens_streamsight": tokens})
        print(f"{meaning:34s} screenshot@{delay}s: {'right' if shot_ok else 'WRONG':5s}  streamsight: "
              f"{'right' if res.get('holds') is True else 'WRONG':5s} (before it happened: "
              f"{'no, right' if early.get('holds') is False else 'WRONG ' + str(early.get('holds'))}; "
              f"{round(secs, 1)} s, ~{tokens} tokens)", flush=True)
    n = len(rows)
    print(f"\nscreenshot right {sum(r['screenshot_right'] for r in rows)}/{n}; streamsight right "
          f"{sum(r['streamsight_right'] for r in rows)}/{n}, and said no before it happened "
          f"{sum(r['streamsight_early_no'] for r in rows)}/{n}")
    return rows


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--delay", type=float, default=1.0)
    ap.add_argument("--timeout", type=float, default=6.0)
    ap.add_argument("--out")
    a = ap.parse_args()
    rows = run(a.delay, a.timeout)
    if a.out:
        Path(a.out).write_text(json.dumps(rows, indent=1))
