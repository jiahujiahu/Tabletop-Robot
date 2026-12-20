"""High-level policies. All receive the same admissible actions, never target IoU."""

import json
from dataclasses import dataclass
from math import isfinite
from pathlib import Path

import numpy as np

from .config import GUARD, MODELS, OBJECTS

ACTIONS = ("top", "side", "push")
FEATURES = (
    *OBJECTS,
    "obstacle_count",
    "confidence",
    "gap_clipped_m",
    *("use_" + a for a in ACTIONS),
)


@dataclass(frozen=True)
class State:
    name: str
    obstacles: int
    confidence: float
    gap: float
    pushed: bool = False
    retry: bool = False

    def features(self, action):
        if (
            self.name not in OBJECTS
            or action not in ACTIONS
            or not 0 <= self.confidence <= 1
        ):
            raise ValueError("Bad observation/action")
        return np.array(
            [
                *(self.name == c for c in OBJECTS),
                self.obstacles,
                self.confidence,
                np.clip(self.gap, -0.05, 0.20),
                *(action == a for a in ACTIONS),
            ],
            dtype=np.float32,
        )

    def key(self, allowed):
        gap_bin = "tight" if self.gap < GUARD else "open"
        return "|".join(
            [
                self.name,
                str(self.obstacles),
                gap_bin,
                str(int(self.pushed)),
                str(int(self.retry)),
                ",".join(sorted(allowed)),
            ]
        )


def allowed_actions(case, state, excluded, can_push):
    # A push is a single restricted recovery option, never an unconstrained policy output.
    direct = (
        []
        if case.adaptive and state.gap < GUARD
        else [a for a in ("top", "side") if a not in excluded]
    )
    if direct:
        return tuple(direct)
    if (
        case.name == "box"
        and case.layout in ("blocked", "clear")
        and can_push
        and not state.pushed
        and not state.retry
        and "push" not in excluded
    ):
        return ("push",)
    return ()


class Forest:
    """Portable, read-only JSON forest. Each tree node stores [feature, threshold, left, right, p]."""

    def __init__(self, data):
        if (
            data.get("format") != "v4-rf-1"
            or tuple(data["features"]) != FEATURES
            or not data["trees"]
        ):
            raise ValueError("Expected a V4 action forest")
        self.data = data

    def probability(self, state, action):
        x = state.features(action)
        total = 0.0
        for tree in self.data["trees"]:
            i = 0
            for _ in range(len(tree)):
                f, t, left, right, p = tree[i]
                if f < 0:
                    if not 0 <= p <= 1:
                        raise ValueError("Invalid leaf probability")
                    total += p
                    break
                i = left if float(x[f]) <= t else right
            else:
                raise ValueError("Invalid tree cycle")
        return total / len(self.data["trees"])


class QTable:
    """Online, off-policy tabular Q-learning over manipulation options."""

    def __init__(self, data=None, alpha=0.35, gamma=0.92):
        if data is not None and data.get("format") != "v4-q-1":
            raise ValueError("Expected a V4 option table")
        data = data or {}
        self.alpha = data.get("alpha", alpha)
        self.gamma = data.get("gamma", gamma)
        if not 0 < self.alpha <= 1 or not 0 <= self.gamma < 1:
            raise ValueError("Invalid learning rate or discount")
        self.q = data.get("q", {})
        self.visits = data.get("visits", {})

    def values(self, key, allowed):
        return {a: float(self.q.get(key, {}).get(a, 0.0)) for a in allowed}

    def update(self, key, action, reward, next_key=None, next_actions=()):
        if (
            action not in ACTIONS
            or not isfinite(reward)
            or bool(next_key) != bool(next_actions)
        ):
            raise ValueError("Invalid transition")
        best = max(self.values(next_key, next_actions).values(), default=0.0)
        old = self.q.setdefault(key, {}).get(action, 0.0)
        self.q[key][action] = old + self.alpha * (reward + self.gamma * best - old)
        visits = self.visits.setdefault(key, {})
        visits[action] = visits.get(action, 0) + 1
        return self.q[key][action]

    def export(self):
        return dict(
            format="v4-q-1",
            alpha=self.alpha,
            gamma=self.gamma,
            q=self.q,
            visits=self.visits,
        )


class Policy:
    def __init__(self, kind="geometry", model=None, training=False, seed=1075):
        if kind not in ("geometry", "ml", "rl") or (training and kind != "rl"):
            raise ValueError("Invalid policy or learning mode")
        self.kind = kind
        self.training = training
        self.rng = np.random.default_rng(seed)
        self.epsilon = 0.0
        self.forest = None
        self.table = None
        self.training_seeds = set()
        if kind == "geometry":
            return
        if training and not model:
            self.table = QTable()
            return
        file = (
            Path(model)
            if model
            else MODELS / ("forest.json" if kind == "ml" else "q.json")
        )
        data = json.loads(file.read_text(encoding="utf8"))
        self.training_seeds = set(data.get("training_seeds", []))
        if kind == "ml":
            self.forest = Forest(data)
        else:
            self.table = QTable(data)

    def choose(self, state, allowed):
        if not allowed:
            raise ValueError("No permitted action")
        if self.forest:
            values = {a: self.forest.probability(state, a) for a in allowed}
        elif self.table:
            values = self.table.values(state.key(allowed), allowed)
        else:
            values = {a: float(len(allowed) - i) for i, a in enumerate(allowed)}
        if not all(isfinite(v) for v in values.values()):
            raise ValueError("Non-finite policy score")
        unseen = []
        if self.training:
            counts = self.table.visits.get(state.key(allowed), {})
            unseen = [a for a in allowed if not counts.get(a)]
        explore = self.training and (bool(unseen) or self.rng.random() < self.epsilon)
        action = (
            str(self.rng.choice(unseen or allowed))
            if explore
            else max(allowed, key=values.get)
        )
        return action, values, explore
