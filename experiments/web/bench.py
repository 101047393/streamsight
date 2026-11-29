"""Act on a page, then find out what happened: one screenshot a second later, or streamsight.

For each scenario: open the page, click its button, and ask whether the known result showed.
- screenshot: the usual habit, one picture taken `--delay` seconds after the click. Whether it could
  answer is checked by whether the answer's text is in that picture (OCR); a model reading a clear
  screenshot rarely misreads it, so this measures timing, which is where the habit fails.
- streamsight: expect('...'), from just after the click, waiting up to `--timeout` seconds.
Tokens: a 1280x720 picture is about (1280*720)/750 image tokens; streamsight's answer is its JSON as text
(about 4 characters a token).

  python experiments/web/bench.py [--delay 1.0] [--timeout 6]
"""
import argparse
import json
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))
from streamsight import core  # noqa: E402
from streamsight.brain import read_text, text_present  # noqa: E402

PAGE = "file://" + str(Path(__file__).parent / "scenarios.html")
CASES = [  # scenario, the result to find, what streamsight is asked
    ("quick", "3 results found", 'a message saying "3 results found"'),
    ("slow", "Report ready", 'a message saying "Report ready"'),
    ("flash", "Card declined", 'an error saying "Card declined"'),
    ("flash", "Payment complete", 'a message saying "Payment complete"'),
    ("dialog", "Are you sure", 'a dialog asking "Are you sure"'),
    ("validate", "Email already taken", 'an error saying "Email already taken"'),
]
IMAGE_TOKENS = round(1280 * 720 / 750)


def run(delay: float, timeout: float):
    from playwright.sync_api import sync_playwright
    rows = []
    for scenario, answer, condition in CASES:
        # The habit: click, wait, one screenshot.
        with sync_playwright() as p:
            b = p.chromium.launch()
            page = b.new_page(viewport={"width": 1280, "height": 720})
            page.goto(f"{PAGE}?s={scenario}")
            page.click("#b")
            time.sleep(delay)
            import cv2
            import numpy as np
            jpg = page.screenshot(type="jpeg", quality=85)
            rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
            shot_ok = text_present(answer, read_text(rgb)) is not None
            b.close()
        # streamsight: click, then expect.
        w = core.start(f"browser:{PAGE}?s={scenario}", 10, wid=scenario)
        end = time.monotonic() + 30
        while w.stats.frames_read == 0 and time.monotonic() < end:
            time.sleep(0.05)
        done = core.act(w, "click", "#b")
        t0 = time.monotonic()
        res = core.expect(w, condition, start=done.get("t"), timeout=timeout)
        secs = time.monotonic() - t0
        w.stop()
        w.done.wait(10)
        text_tokens = round(len(json.dumps(res)) / 4)
        rows.append({"scenario": scenario, "answer": answer, "screenshot_found": shot_ok,
                     "streamsight_found": res.get("holds") is True, "streamsight_when": list(res.get("text_found", {}))[:1],
                     "streamsight_seconds": round(secs, 1), "tokens_screenshot": IMAGE_TOKENS, "tokens_streamsight": text_tokens})
        r = rows[-1]
        print(f"{scenario:9s} {answer!r:24s} screenshot@{delay}s: {'found' if shot_ok else 'MISSED':6s}  "
              f"streamsight: {'found' if r['streamsight_found'] else 'MISSED':6s} at {r['streamsight_when']} "
              f"({r['streamsight_seconds']} s, ~{text_tokens} tokens vs ~{IMAGE_TOKENS})", flush=True)
    n = len(rows)
    print(f"\nscreenshot found {sum(r['screenshot_found'] for r in rows)}/{n}; "
          f"streamsight found {sum(r['streamsight_found'] for r in rows)}/{n}; "
          f"tokens per check ~{IMAGE_TOKENS} vs ~{round(sum(r['tokens_streamsight'] for r in rows) / n)}")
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
