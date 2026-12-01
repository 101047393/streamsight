"""Watching and driving a real web page: act, then expect what follows, with no screenshot."""
from pathlib import Path

import pytest

pytest.importorskip("playwright")

from streamsight import core  # noqa: E402

PAGE = "browser:file://" + str(Path(__file__).parent / "pages" / "save.html")


def test_act_then_expect_on_a_live_page(monkeypatch):
    monkeypatch.delenv("STREAMSIGHT_VLM_URL", raising=False)  # text only: OCR answers quoted text
    monkeypatch.delenv("STREAMSIGHT_VLM_PROVIDER", raising=False)
    w = core.start(PAGE, 8, wid="b")
    try:
        import time
        end = time.monotonic() + 30
        while w.stats.frames_read == 0 and time.monotonic() < end:
            time.sleep(0.1)
        assert w.stats.frames_read > 0, w.events
        before = core.expect(w, 'a message saying "Saved"')
        assert before["holds"] is False
        assert core.act(w, "fill", "Display name", "Ada")["ok"]
        done = core.act(w, "click", "Save changes")
        assert done["ok"], done
        res = core.expect(w, 'a message saying "Saved: Ada"', timeout=10)
        assert res["holds"] is True, res
        assert res["confidence"].startswith("text only")
        missing = core.act(w, "click", "No such button")
        assert missing["ok"] is False and "error" in missing
    finally:
        w.stop()
        w.done.wait(10)


def test_measured_checks_on_a_live_page():
    w = core.start("browser:file://" + str(Path(__file__).parent / "pages" / "grey.html"), 10, wid="g")
    try:
        import time
        end = time.monotonic() + 30
        while w.stats.frames_read == 0 and time.monotonic() < end:
            time.sleep(0.1)
        time.sleep(0.3)
        assert core.check(w, "disabled", "css:#b")["holds"] is False
        done = core.act(w, "click", "Save draft")
        since = done["t"] - 0.1
        assert core.expect_measured(w, "disabled", "css:#b", timeout=5)["holds"] is True
        grey = core.expect_measured(w, "greyed", "text:Save draft", since=since, timeout=5)
        assert grey["holds"] is True and grey["now"]["saturation"] < grey["before"]["saturation"], grey
    finally:
        w.stop()
        w.done.wait(10)
