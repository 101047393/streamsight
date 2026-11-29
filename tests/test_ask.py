"""ask and expect against a stand-in vision model (an OpenAI-compatible server in a thread)."""
import json
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer

import pytest

from streamsight import core

REPLIES = []


class Fake(BaseHTTPRequestHandler):
    def do_POST(self):
        body = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
        REPLIES.append(body)
        text = self.server.reply(body)
        out = json.dumps({"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 100}}).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(out)))
        self.end_headers()
        self.wfile.write(out)

    def log_message(self, *a):
        pass


@pytest.fixture
def model(monkeypatch):
    srv = HTTPServer(("127.0.0.1", 0), Fake)
    srv.reply = lambda body: '{"holds": true, "when": 8.0, "evidence": "a white square"}'
    threading.Thread(target=srv.serve_forever, daemon=True).start()
    monkeypatch.setenv("STREAMSIGHT_VLM_URL", f"http://127.0.0.1:{srv.server_port}/v1")
    monkeypatch.setenv("STREAMSIGHT_VLM_MODEL", "fake")
    monkeypatch.setenv("NO_PROXY", "127.0.0.1")
    monkeypatch.setenv("no_proxy", "127.0.0.1")
    REPLIES.clear()
    yield srv
    srv.shutdown()


def watched(video):
    w = core.start(video, 4)
    assert w.done.wait(60)
    return w


def test_ask_sends_frames_with_times_and_text(video, model):
    model.reply = lambda body: "A red ball rolls from left to right between 5 and 12 s."
    res = core.ask(watched(video), "What moves?", start=4, end=13)
    assert res["answer"].startswith("A red ball")
    REPLIES[:] = [r for r in REPLIES if r["messages"][1]["content"][-1]["text"].endswith("What moves?")]
    assert all(4 <= t <= 13 for t in res["frames"]) and len(res["frames"]) >= 4
    content = REPLIES[-1]["messages"][1]["content"]
    assert sum(c["type"] == "image_url" for c in content) == len(res["frames"])
    assert "[frame at" in content[0]["text"] and content[-1]["text"].endswith("What moves?")
    # what the continuous perception measured goes with the question, as words
    assert content[-1]["text"].startswith("Events measured from every frame")


def test_expect_model_only(video, model):
    res = core.expect(watched(video), "a white square is visible", t=14.0)
    assert res["holds"] is True and res["confidence"] == "model only" and res["frames"] == [14.0]


def test_expect_text_disagreement_is_unclear(video, model):
    # The film has no text at all: the model saying a quoted text is there must not be believed.
    res = core.expect(watched(video), 'a sign saying "Game over"', t=8.0)
    assert res["holds"] == "unclear" and res["confidence"] == "model and text disagree" and res["model_said"] is True


def test_expect_without_model_falls_back_to_text(video, monkeypatch):
    monkeypatch.delenv("STREAMSIGHT_VLM_URL", raising=False)
    res = core.expect(watched(video), 'no "Game over" on screen', t=8.0)
    assert res["holds"] is True and res["confidence"].startswith("text only")


def test_events_keep_measured_times_and_ask_gets_them(video, model):
    model.reply = lambda body: ("a red ball appeared" if "before (" in body["messages"][1]["content"][-1]["text"]
                                else "It rolled.")
    w = watched(video)
    evs = core.describe(w)
    assert evs and all(e["what"] == "a red ball appeared" for e in evs)
    measured_times = [g["t"] for g in core.measured(w)]
    assert [e["t"] for e in evs] == [round(t, 3) for t in measured_times]  # the times are ours
    assert any(5 <= e["t"] < 6 for e in evs) and any("cut" in e["kinds"] for e in evs)
    core.ask(w, "What happened?")
    prompt = REPLIES[-1]["messages"][1]["content"][-1]["text"]
    assert prompt.startswith("Events measured from every frame") and "use these times and no others" in prompt
    n = len(REPLIES)
    core.describe(w)
    assert len(REPLIES) == n  # described once
