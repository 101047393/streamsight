"""A web page as a live source: streamsight watches the page Claude is working on.

  browser:<url>         streamsight opens the page in its own Chromium; `act` drives it
                        (goto, click, fill, press, scroll), so Claude acts and then asks `expect`
  browser-cdp:<url>     attach to a browser that is already running with remote debugging
                        (e.g. http://localhost:9222) and watch its first page; nothing is driven

Playwright must be used from one thread, so the browser lives in a thread of its own: it takes a
screenshot `fps` times a second for the watcher, and runs the actions queued for it in between.
"""
from __future__ import annotations

import os
import queue
import threading
import time
from typing import Iterator

import cv2
import numpy as np

_sessions: dict[str, "Browser"] = {}


def is_browser(source: str) -> bool:
    return source.startswith(("browser:", "browser-cdp:"))


class Browser:
    def __init__(self, source: str, fps: float = 10.0, width: int = 1280, height: int = 720):
        self.source, self.fps, self.size = source, fps, (width, height)
        self.frames: queue.Queue = queue.Queue(maxsize=int(fps * 5))
        self.actions: queue.Queue = queue.Queue()
        self.stopped = threading.Event()
        self.ready = threading.Event()
        self.error: str | None = None
        self.url = ""
        self.t0 = 0.0
        self._thread = threading.Thread(target=self._run, daemon=True, name="browser")
        self._thread.start()
        if not self.ready.wait(60):
            raise RuntimeError("the browser did not start within 60 s")
        if self.error:
            raise RuntimeError(self.error)
        _sessions[source] = self

    # -- the browser's own thread ----------------------------------------------------------
    def _run(self):
        try:
            from playwright.sync_api import sync_playwright
        except ImportError:
            self.error = "playwright is not installed: pip install 'streamsight[browser]'"
            self.ready.set()
            return
        try:
            with sync_playwright() as p:
                if self.source.startswith("browser-cdp:"):
                    b = p.chromium.connect_over_cdp(self.source[len("browser-cdp:"):])
                    ctx = b.contexts[0] if b.contexts else b.new_context()
                    page = ctx.pages[0] if ctx.pages else ctx.new_page()
                    self.driven = False
                else:
                    exe = os.environ.get("STREAMSIGHT_CHROMIUM")
                    b = p.chromium.launch(**({"executable_path": exe} if exe else {}))
                    page = b.new_page(viewport={"width": self.size[0], "height": self.size[1]})
                    page.goto(self.source[len("browser:"):], wait_until="domcontentloaded")
                    self.driven = True
                self.t0 = time.monotonic()
                self.ready.set()
                interval = 1.0 / self.fps
                nxt = time.monotonic()
                while not self.stopped.is_set():
                    while True:  # actions first: they change what the next frame shows
                        try:
                            act, done = self.actions.get_nowait()
                        except queue.Empty:
                            break
                        done["result"] = self._do(page, act)
                        done["event"].set()
                    now = time.monotonic()
                    if now < nxt:
                        time.sleep(min(nxt - now, 0.02))
                        continue
                    nxt += interval
                    if nxt < now:
                        nxt = now + interval
                    jpg = page.screenshot(type="jpeg", quality=85)
                    rgb = cv2.cvtColor(cv2.imdecode(np.frombuffer(jpg, np.uint8), cv2.IMREAD_COLOR), cv2.COLOR_BGR2RGB)
                    self.url = page.url
                    try:
                        self.frames.put((now - self.t0, rgb), timeout=1.0)
                    except queue.Full:
                        pass  # the watcher is behind: drop a frame rather than fall further behind
                b.close()
        except Exception as e:  # report it to whoever waits
            self.error = f"browser: {type(e).__name__}: {e}"
            self.ready.set()
        finally:
            self.frames.put(None)

    def _do(self, page, act: dict) -> dict:
        kind = act.get("action")
        target, text = act.get("target"), act.get("text")
        try:
            if kind == "goto":
                page.goto(target, wait_until="domcontentloaded")
            elif kind == "click":  # visible text first, then a CSS selector
                loc = page.get_by_text(target, exact=False).first if not _looks_css(target) else page.locator(target).first
                loc.click(timeout=5000)
            elif kind == "fill":
                loc = page.get_by_label(target).first if not _looks_css(target) else page.locator(target).first
                loc.fill(text or "", timeout=5000)
            elif kind == "press":
                page.keyboard.press(target)
            elif kind == "scroll":
                page.mouse.wheel(0, float(target or 600))
            elif kind == "inspect":  # read, do nothing: the element's state as the page holds it
                loc = page.locator(target[4:]).first if target.startswith("css:") else page.get_by_text(target, exact=False).first
                if loc.count() == 0:
                    return {"ok": True, "found": False}
                info = loc.evaluate("""el => { const s = getComputedStyle(el); const r = el.getBoundingClientRect();
                    const c = el.closest('button,input,select,textarea,a,[role=button]') || el;
                    return {text: (el.innerText || el.value || '').slice(0, 200), disabled: !!(c.disabled || c.getAttribute('aria-disabled') === 'true'),
                            visible: r.width > 0 && r.height > 0 && s.visibility !== 'hidden' && s.display !== 'none' && +s.opacity > 0,
                            box: [Math.round(r.x), Math.round(r.y), Math.round(r.width), Math.round(r.height)],
                            color: s.color, background: getComputedStyle(c).backgroundColor, opacity: +s.opacity}; }""")
                return {"ok": True, "found": True, **info, "t": round(time.monotonic() - self.t0, 2)}
            else:
                return {"ok": False, "error": f"unknown action {kind!r}: goto, click, fill, press, scroll"}
            return {"ok": True, "t": round(time.monotonic() - self.t0, 2), "url": page.url}
        except Exception as e:
            return {"ok": False, "error": f"{type(e).__name__}: {str(e).splitlines()[0][:200]}",
                    "t": round(time.monotonic() - self.t0, 2)}

    # -- from any thread -------------------------------------------------------------------
    def act(self, action: str, target: str | None = None, text: str | None = None, timeout: float = 15.0) -> dict:
        if not getattr(self, "driven", False) and action != "inspect":
            return {"ok": False, "error": "this browser is only watched (browser-cdp:); drive it yourself"}
        done = {"event": threading.Event()}
        self.actions.put(({"action": action, "target": target, "text": text}, done))
        if not done["event"].wait(timeout):
            return {"ok": False, "error": "the browser did not answer in time"}
        return done["result"]

    def stream(self) -> Iterator[tuple[float, np.ndarray]]:
        while True:
            item = self.frames.get()
            if item is None:
                return
            yield item

    def stop(self):
        self.stopped.set()
        if _sessions.get(self.source) is self:
            del _sessions[self.source]  # the same page opened again gets a browser of its own


def _looks_css(s: str | None) -> bool:
    return bool(s) and (s[0] in "#.[" or s.startswith(("css=", "xpath=")) or ">" in s)


def session(source: str) -> Browser | None:
    b = _sessions.get(source)
    return b if b is not None and not b.stopped.is_set() else None
