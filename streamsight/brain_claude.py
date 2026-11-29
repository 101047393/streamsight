"""The vision model as Claude, through the Anthropic SDK. Chosen with STREAMSIGHT_VLM_PROVIDER=anthropic.

  STREAMSIGHT_VLM_MODEL   the Claude model (default claude-opus-5-5)
  STREAMSIGHT_VLM_EFFORT  optional: low / medium / high (the model's own default otherwise)
Credentials are the SDK's own: ANTHROPIC_API_KEY, ANTHROPIC_AUTH_TOKEN or an `ant auth login` profile.
"""
from __future__ import annotations

import base64
import os
import time
from functools import lru_cache

import cv2
import numpy as np

DEFAULT_MODEL = "claude-opus-5-5"


@lru_cache(maxsize=None)
def _client():
    import anthropic

    return anthropic.Anthropic()


def _image(rgb: np.ndarray, width: int) -> dict:
    h, w = rgb.shape[:2]
    if w > width:
        rgb = cv2.resize(rgb, (width, round(h * width / w)), interpolation=cv2.INTER_AREA)
    ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return {"type": "image", "source": {"type": "base64", "media_type": "image/jpeg",
                                        "data": base64.standard_b64encode(buf.tobytes()).decode("utf-8")}}


def ask_claude(frames, prompt: str, system: str, max_tokens: int = 16000, width: int = 1024):
    """Same contract as brain.ask_model: (answer text, usage dict); raises brain.VLMUnavailable."""
    import anthropic

    from .brain import VLMUnavailable

    content = []
    for t, rgb, lines in frames:
        said = "; ".join(f"\"{ln['text']}\" at x={ln['box'][0]} y={ln['box'][1]}" for ln in lines[:40]) or "none"
        content.append({"type": "text", "text": f"[frame at {t:.2f} s; text read: {said}]"})
        content.append(_image(rgb, width))
    content.append({"type": "text", "text": prompt})
    kwargs = {}
    effort = os.environ.get("STREAMSIGHT_VLM_EFFORT")
    if effort:
        kwargs["output_config"] = {"effort": effort}
    t0 = time.monotonic()
    try:
        response = _client().beta.messages.create(
            model=os.environ.get("STREAMSIGHT_VLM_MODEL") or DEFAULT_MODEL,
            max_tokens=max_tokens,
            system=system,
            messages=[{"role": "user", "content": content}],
            # On a policy decline the API re-runs the request on a fallback model chosen by category.
            betas=["server-side-fallback-2026-07-01"],
            fallbacks="default",
            **kwargs,
        )
    except anthropic.AuthenticationError:
        raise VLMUnavailable("Claude: no valid credentials (ANTHROPIC_API_KEY or `ant auth login`)")
    except anthropic.PermissionDeniedError as e:
        raise VLMUnavailable(f"Claude: permission denied: {e.message}")
    except anthropic.NotFoundError as e:
        raise VLMUnavailable(f"Claude: model or endpoint not found: {e.message}")
    except anthropic.BadRequestError as e:
        raise VLMUnavailable(f"Claude: bad request: {e.message}")
    except anthropic.RateLimitError as e:
        raise VLMUnavailable(f"Claude: rate limited (retry after {e.response.headers.get('retry-after', '?')} s)")
    except anthropic.APIStatusError as e:
        raise VLMUnavailable(f"Claude: API error {e.status_code}: {e.message}")
    except anthropic.APIConnectionError:
        raise VLMUnavailable("Claude: could not reach the API")
    if response.stop_reason == "refusal":
        category = getattr(response.stop_details, "category", None) if response.stop_details else None
        raise VLMUnavailable(f"Claude declined to answer (category: {category})")
    text = "".join(b.text for b in response.content if b.type == "text").strip()
    u = response.usage
    usage = {"prompt_tokens": u.input_tokens, "completion_tokens": u.output_tokens,
             "seconds": round(time.monotonic() - t0, 2), "model": response.model}
    return text, usage
