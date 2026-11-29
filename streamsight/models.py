"""The two models of the perception layer, both run on CPU through onnxruntime.

- ClipEncoder: cheap, always on. Image and text into one 512-d space, so a goal written in words
  can be compared with any crop of a frame (goal-aware attention, memory search).
- SmolVLMCaptioner: dear, called rarely. Turns a frame into words, for the long-term memory
  (ProVideLLM keeps old content as text) and to check what CLIP only suspects.

A HashEncoder stands in for CLIP in tests and where no weights can be had.
"""
from __future__ import annotations

import json
import os
import threading
from functools import lru_cache
from pathlib import Path

import cv2
import numpy as np

CLIP_REPO = "Xenova/clip-vit-base-patch32"
VLM_REPO = os.environ.get("STREAMSIGHT_VLM", "HuggingFaceTB/SmolVLM-500M-Instruct")


def _fetch(repo: str, filename: str) -> str:
    from huggingface_hub import hf_hub_download

    return hf_hub_download(repo, filename)


def _session(path: str):
    import onnxruntime as ort

    opts = ort.SessionOptions()
    opts.intra_op_num_threads = int(os.environ.get("STREAMSIGHT_THREADS", "0")) or os.cpu_count() or 4
    opts.log_severity_level = 3
    return ort.InferenceSession(path, opts, providers=["CPUExecutionProvider"])


def _normalize(v: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(v, axis=-1, keepdims=True)
    return v / np.maximum(n, 1e-8)


def square(img: np.ndarray, size: int) -> np.ndarray:
    """Letterbox an RGB image into size x size without stretching it."""
    h, w = img.shape[:2]
    s = size / max(h, w)
    nh, nw = max(1, round(h * s)), max(1, round(w * s))
    r = cv2.resize(img, (nw, nh), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_CUBIC)
    out = np.zeros((size, size, 3), np.uint8)
    y, x = (size - nh) // 2, (size - nw) // 2
    out[y : y + nh, x : x + nw] = r
    return out


class Encoder:
    dim = 512

    def images(self, crops: list[np.ndarray]) -> np.ndarray:  # RGB uint8 -> (n, dim), unit length
        raise NotImplementedError

    def text(self, s: str) -> np.ndarray:
        raise NotImplementedError


class ClipEncoder(Encoder):
    MEAN = np.array([0.48145466, 0.4578275, 0.40821073], np.float32)
    STD = np.array([0.26862954, 0.26130258, 0.27577711], np.float32)

    def __init__(self, repo: str = CLIP_REPO, batch: int = 16):
        from tokenizers import Tokenizer

        self.vision = _session(_fetch(repo, "onnx/vision_model_quantized.onnx"))
        self.textm = _session(_fetch(repo, "onnx/text_model_quantized.onnx"))
        self.tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        self.batch = batch
        self._lock = threading.Lock()
        self._text_cache: dict[str, np.ndarray] = {}

    def images(self, crops):
        if not crops:
            return np.zeros((0, self.dim), np.float32)
        out = []
        for i in range(0, len(crops), self.batch):
            px = np.stack([square(c, 224) for c in crops[i : i + self.batch]]).astype(np.float32) / 255.0
            px = ((px - self.MEAN) / self.STD).transpose(0, 3, 1, 2)
            with self._lock:
                out.append(self.vision.run(None, {"pixel_values": px})[0])
        return _normalize(np.concatenate(out).astype(np.float32))

    def text(self, s):
        if s not in self._text_cache:
            ids = self.tok.encode(s).ids[:77]
            with self._lock:
                e = self.textm.run(None, {"input_ids": np.array([ids], np.int64)})[0][0]
            self._text_cache[s] = _normalize(e.astype(np.float32))
        return self._text_cache[s]


class HashEncoder(Encoder):
    """No weights: colour/edge statistics for images, hashed words for text. Only good for tests."""

    def images(self, crops):
        rows = []
        for c in crops:
            sm = cv2.resize(c, (16, 16), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
            hsv = cv2.cvtColor(cv2.resize(c, (32, 32)), cv2.COLOR_RGB2HSV)
            hist = cv2.calcHist([hsv], [0, 1], None, [8, 8], [0, 180, 0, 256]).ravel()
            v = np.concatenate([sm.ravel(), hist / (hist.sum() + 1e-6) * 4])
            rows.append(np.resize(v, self.dim))
        return _normalize(np.array(rows, np.float32)) if rows else np.zeros((0, self.dim), np.float32)

    def text(self, s):
        v = np.zeros(self.dim, np.float32)
        for w in s.lower().split():
            v[hash(w) % self.dim] += 1
        return _normalize(v)


class SmolVLMCaptioner:
    """SmolVLM-256M driven by hand: vision encoder, token embeddings, then the decoder with its cache."""

    def __init__(self, repo: str = VLM_REPO, max_new_tokens: int = 48):
        from tokenizers import Tokenizer

        self.vision = _session(_fetch(repo, "onnx/vision_encoder_int8.onnx"))
        self.embed = _session(_fetch(repo, "onnx/embed_tokens_int8.onnx"))
        self.decoder = _session(_fetch(repo, "onnx/decoder_model_merged_int8.onnx"))
        self.tok = Tokenizer.from_file(_fetch(repo, "tokenizer.json"))
        cfg = json.loads(Path(_fetch(repo, "config.json")).read_text())
        t = cfg["text_config"]
        self.layers, self.kv_heads = t["num_hidden_layers"], t["num_key_value_heads"]
        self.head_dim = t.get("head_dim") or t["hidden_size"] // t["num_attention_heads"]
        self.image_token = cfg["image_token_id"]
        self.image_seq = json.loads(Path(_fetch(repo, "processor_config.json")).read_text())["image_seq_len"]
        self.eos = {self.tok.token_to_id(x) for x in ("<end_of_utterance>", "<|im_end|>", "<|endoftext|>")} - {None}
        self.max_new_tokens = max_new_tokens
        self._lock = threading.Lock()

    def _prompt(self, question: str) -> list[int]:
        img = "<fake_token_around_image><global-img>" + "<image>" * self.image_seq + "<fake_token_around_image>"
        text = f"<|im_start|>User:{img}{question}<end_of_utterance>\nAssistant:"
        return self.tok.encode(text, add_special_tokens=False).ids

    def ask(self, rgb: np.ndarray, question: str = "Describe what is happening in this image in one sentence.",
            max_new_tokens: int | None = None) -> str:
        px = cv2.resize(rgb, (512, 512), interpolation=cv2.INTER_AREA).astype(np.float32) / 255.0
        px = ((px - 0.5) / 0.5).transpose(2, 0, 1)[None, None]
        mask = np.ones((1, 1, 512, 512), np.bool_)
        ids = np.array([self._prompt(question)], np.int64)
        with self._lock:
            feats = self.vision.run(None, {"pixel_values": px, "pixel_attention_mask": mask})[0]
            emb = self.embed.run(None, {"input_ids": ids})[0]
            where = np.where(ids[0] == self.image_token)[0]
            emb[0, where] = feats.reshape(-1, feats.shape[-1])[: len(where)]
            past = {
                f"past_key_values.{i}.{kv}": np.zeros((1, self.kv_heads, 0, self.head_dim), np.float32)
                for i in range(self.layers) for kv in ("key", "value")
            }
            n = emb.shape[1]
            pos = np.arange(n, dtype=np.int64)[None]
            out: list[int] = []
            for _ in range(max_new_tokens or self.max_new_tokens):
                res = self.decoder.run(None, {"inputs_embeds": emb, "attention_mask": np.ones((1, n), np.int64),
                                              "position_ids": pos, **past})
                nxt = int(res[0][0, -1].argmax())
                if nxt in self.eos:
                    break
                out.append(nxt)
                past = {k: v for k, v in zip(past.keys(), res[1:])}
                emb = self.embed.run(None, {"input_ids": np.array([[nxt]], np.int64)})[0]
                pos = np.array([[n]], np.int64)
                n += 1
        return _whole_sentences(self.tok.decode(out).strip())


def _whole_sentences(text: str) -> str:
    """Generation stops at a token budget; drop the sentence it cut off, if a whole one comes before it."""
    if text.endswith((".", "!", "?")):
        return text
    cut = max(text.rfind(". "), text.rfind("! "), text.rfind("? "))
    return text[:cut + 1] if cut > 0 else text


@lru_cache(maxsize=None)
def default_encoder(kind: str = "clip") -> Encoder:
    return HashEncoder() if kind == "hash" else ClipEncoder()


@lru_cache(maxsize=None)
def default_captioner() -> SmolVLMCaptioner:
    return SmolVLMCaptioner()
