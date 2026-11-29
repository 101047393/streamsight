import os
import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent))
from synth import make_video  # noqa: E402


@pytest.fixture(scope="session")
def video(tmp_path_factory):
    return make_video(str(tmp_path_factory.mktemp("v") / "synth.mp4"))


def have_models() -> bool:
    os.environ.setdefault("HF_HUB_OFFLINE", "1")
    try:
        from huggingface_hub import try_to_load_from_cache
        from streamsight.models import CLIP_REPO, VLM_REPO
        return all(isinstance(try_to_load_from_cache(r, f), str) for r, f in
                   [(CLIP_REPO, "onnx/vision_model_quantized.onnx"), (VLM_REPO, "onnx/decoder_model_merged_int8.onnx")])
    except Exception:
        return False
