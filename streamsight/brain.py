"""The two readers behind `ask` and `expect`: text read off the frames (OCR, on this machine) and a
vision-language model on an OpenAI-compatible server (vLLM serving Qwen3-VL, say).

Choose the model with STREAMSIGHT_VLM_PROVIDER: "openai" (default; any OpenAI-compatible server, such
as vLLM serving Qwen3-VL) or "anthropic" (Claude, through the Anthropic SDK: brain_claude.py).
For "openai":
  STREAMSIGHT_VLM_URL    e.g. https://<pod>-8000.proxy.runpod.net/v1
  STREAMSIGHT_VLM_MODEL  e.g. Qwen/Qwen3-VL-8B-Instruct-FP8
  STREAMSIGHT_VLM_KEY    the server's API key, or STREAMSIGHT_VLM_KEY_FILE a file holding it
"""
from __future__ import annotations

import base64
import json
import os
import re
import threading
import time
import urllib.request
from functools import lru_cache

import cv2
import numpy as np


# -- OCR ------------------------------------------------------------------------------------
@lru_cache(maxsize=None)
def _ocr_engine():
    from rapidocr_onnxruntime import RapidOCR

    return RapidOCR()


_ocr_lock = threading.Lock()


def read_text(rgb: np.ndarray, min_score: float = 0.6) -> list[dict]:
    """[{text, box: [x, y, w, h], score}] in the frame's own pixels."""
    with _ocr_lock:
        res, _ = _ocr_engine()(rgb)
    out = []
    for quad, text, score in res or []:
        score = float(score)
        if score < min_score:
            continue
        xs, ys = [p[0] for p in quad], [p[1] for p in quad]
        out.append({"text": text, "box": [int(min(xs)), int(min(ys)), int(max(xs) - min(xs)), int(max(ys) - min(ys))],
                    "score": round(score, 2)})
    return out


def _norm(s: str) -> str:
    return re.sub(r"[^0-9a-z]+", "", s.lower())


def text_present(needle: str, lines: list[dict]) -> dict | None:
    """The OCR line holding `needle`, ignoring case, spaces and punctuation (OCR drops spaces)."""
    n = _norm(needle)
    if not n:
        return None
    for ln in lines:
        if n in _norm(ln["text"]):
            return ln
    return None


def quoted(s: str) -> list[str]:
    """Text a condition names in quotes: "..." '...' “...” ‘...’ 「...」."""
    return [m for pair in re.findall(r'"([^"]+)"|“([^”]+)”|‘([^’]+)’|「([^」]+)」|\'([^\']{2,})\'', s) for m in pair if m]


# -- the model ------------------------------------------------------------------------------
class VLMUnavailable(RuntimeError):
    pass


def _config():
    url = os.environ.get("STREAMSIGHT_VLM_URL")
    model = os.environ.get("STREAMSIGHT_VLM_MODEL")
    key = os.environ.get("STREAMSIGHT_VLM_KEY")
    if not key and os.environ.get("STREAMSIGHT_VLM_KEY_FILE"):
        key = open(os.environ["STREAMSIGHT_VLM_KEY_FILE"]).read().strip()
    if not url or not model:
        raise VLMUnavailable("no vision model configured (STREAMSIGHT_VLM_URL, STREAMSIGHT_VLM_MODEL)")
    return url.rstrip("/"), model, key or "none"


def _jpeg_b64(rgb: np.ndarray, width: int) -> str:
    h, w = rgb.shape[:2]
    if w > width:
        rgb = cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return base64.b64encode(buf.tobytes()).decode()


SYSTEM = ("You look at frames of a video for an agent who cannot see them. Each frame comes with its time in "
          "seconds and the text that was read off it. Answer only from what the frames show. Be brief and "
          "concrete: what, when (seconds) and where in the frame. If the frames do not show enough to tell, "
          "say so plainly; never guess.")


def configured() -> str | None:
    """Which vision model is set up, or None."""
    if os.environ.get("STREAMSIGHT_VLM_PROVIDER") == "anthropic":
        return "anthropic"
    return "openai" if os.environ.get("STREAMSIGHT_VLM_URL") and os.environ.get("STREAMSIGHT_VLM_MODEL") else None


def ask_model(frames: list[tuple[float, np.ndarray, list[dict]]], prompt: str, max_tokens: int = 300,
              width: int = 896) -> tuple[str, dict]:
    if os.environ.get("STREAMSIGHT_VLM_PROVIDER") == "anthropic":
        from .brain_claude import ask_claude
        return ask_claude(frames, prompt, SYSTEM)  # it sets its own token ceiling: thinking counts too
    url, model, key = _config()
    content = []
    for t, rgb, lines in frames:
        said = "; ".join(f"\"{ln['text']}\" at x={ln['box'][0]} y={ln['box'][1]}" for ln in lines[:40]) or "none"
        content.append({"type": "text", "text": f"[frame at {t:.2f} s; text read: {said}]"})
        content.append({"type": "image_url", "image_url": {"url": "data:image/jpeg;base64," + _jpeg_b64(rgb, width)}})
    content.append({"type": "text", "text": prompt})
    body = json.dumps({"model": model, "temperature": 0, "max_tokens": max_tokens, "repetition_penalty": 1.1,
                       "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": content}]}).encode()
    req = urllib.request.Request(url + "/chat/completions", body, {
        "Content-Type": "application/json", "Authorization": f"Bearer {key}", "User-Agent": "streamsight/0.1"})
    t0 = time.monotonic()
    try:
        with urllib.request.urlopen(req, timeout=180) as r:
            res = json.load(r)
    except Exception as e:  # report, do not pretend
        detail = getattr(e, "read", lambda: b"")().decode(errors="replace")[:300]
        raise VLMUnavailable(f"vision model call failed: {type(e).__name__}: {e} {detail}".strip())
    usage = res.get("usage", {})
    usage["seconds"] = round(time.monotonic() - t0, 2)
    return res["choices"][0]["message"]["content"].strip(), usage


def parse_json(text: str) -> dict | None:
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None
    try:
        return json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
