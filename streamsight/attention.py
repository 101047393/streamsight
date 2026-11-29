"""Layer 1b and 4: goal-aware attention, and the decision to speak.

A goal is a sentence. Every crop the gate lets through (changed tiles, moving regions, the whole
frame) is scored against each goal, so only what is both new and relevant goes on (QueryStream's
query-aware pruning). Whether to tell Claude is decided apart from perceiving (Dispider): a goal
fires when its score stands out from its own recent history and from the background prompts,
holds for a few frames, and is not in its cool-down; then, optionally, the VLM is asked whether
it is really there before anyone is woken.

CLIP's raw cosine is a poor absolute measure (0.2 to 0.3 for nearly everything), so the decision
uses the score against the goal's own running baseline, which is what makes it work on any video.
"""
from __future__ import annotations

from collections import deque
from dataclasses import dataclass, field

import numpy as np

from .gate import Box
from .models import Encoder

NEGATIVES = ["an empty scene", "a blurry image", "a plain background", "nothing in particular"]


@dataclass
class Goal:
    id: str
    text: str
    z: float = 2.5  # how far above its own baseline a score must be
    margin: float = 0.0  # how far above the best background prompt
    persist: int = 2  # analysed frames in a row
    cooldown: float = 5.0  # seconds before the goal may fire again
    verify: bool = True
    history: deque = field(default_factory=lambda: deque(maxlen=120))
    streak: int = 0
    last_fired: float = -1e9
    armed: bool = True
    vector: np.ndarray | None = None

    def describe(self) -> dict:
        return {"id": self.id, "text": self.text, "z": self.z, "persist": self.persist, "cooldown": self.cooldown,
                "verify": self.verify, "armed": self.armed}


@dataclass
class Hit:
    goal: Goal
    score: float
    zscore: float
    box: Box
    source: str  # "frame", "tile", "region"


class GoalAttention:
    def __init__(self, encoder: Encoder, warmup: int = 6):
        self.encoder = encoder
        self.goals: dict[str, Goal] = {}
        self.warmup = warmup
        self._neg = np.stack([encoder.text(n) for n in NEGATIVES])

    def _vector(self, text: str) -> np.ndarray:
        v = self.encoder.text(text) + self.encoder.text(f"a picture of {text}") + self.encoder.text(f"a screenshot showing {text}")
        return v / np.linalg.norm(v)

    def set_goals(self, goals: list[Goal]):
        old = self.goals
        self.goals = {}
        for g in goals:
            if g.id in old and old[g.id].text == g.text:
                g.history, g.last_fired = old[g.id].history, old[g.id].last_fired
            g.vector = self._vector(g.text)
            self.goals[g.id] = g

    @property
    def matrix(self) -> np.ndarray | None:
        if not self.goals:
            return None
        return np.stack([g.vector for g in self.goals.values()])

    def relevance(self, embs: np.ndarray) -> np.ndarray:
        """(n crops,) the best goal score of each crop: what goal-aware pruning keeps."""
        m = self.matrix
        if m is None or len(embs) == 0:
            return np.zeros(len(embs))
        return (embs @ m.T).max(1)

    def step(self, t: float, embs: np.ndarray, boxes: list[Box], sources: list[str]) -> list[Hit]:
        """Score the crops of one analysed frame; return the goals that fire now."""
        hits: list[Hit] = []
        if not self.goals or len(embs) == 0:
            return hits
        sims = embs @ self.matrix.T  # (crops, goals)
        neg = (embs @ self._neg.T).max(1)
        for j, g in enumerate(self.goals.values()):
            col = sims[:, j]
            i = int(col.argmax())
            s = float(col[i])
            hist = np.array(g.history) if g.history else np.array([s])
            mu, sd = float(np.median(hist)), float(max(np.std(hist), 0.008))
            z = (s - mu) / sd
            ready = len(g.history) >= self.warmup
            hot = ready and z >= g.z and s - float(neg[i]) >= g.margin
            g.history.append(s if not hot else mu + 0.5 * (s - mu))  # a hit does not become the new normal at once
            if hot:
                g.streak += 1
            else:
                g.streak = 0
                if z < g.z * 0.5:
                    g.armed = True  # hysteresis: must fall back before it may fire again
            if hot and g.armed and g.streak >= g.persist and t - g.last_fired >= g.cooldown:
                hits.append(Hit(g, s, z, boxes[i], sources[i]))
        return hits

    def fired(self, hit: Hit, t: float):
        hit.goal.last_fired, hit.goal.armed, hit.goal.streak = t, False, 0
