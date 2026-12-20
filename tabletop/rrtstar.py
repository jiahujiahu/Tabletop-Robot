"""Bounded RRT* for collision-checked joint paths, independent of PyBullet."""

import math
from dataclasses import dataclass

import numpy as np


@dataclass
class Search:
    path: list
    nodes: int
    rewires: int
    first_cost: float | None
    final_cost: float | None


def length(path):
    return sum(
        float(np.linalg.norm(b - a)) for a, b in zip(path, path[1:], strict=False)
    )


def shortcut(path, clear):
    """Remove intermediate nodes only when the entire replacement edge is valid."""
    if len(path) < 3:
        return path
    i = 0
    out = [path[0]]
    while i < len(path) - 1:
        j = len(path) - 1
        while j > i + 1 and not clear(path[i], path[j]):
            j -= 1
        out.append(path[j])
        i = j
    return out


def search(
    start,
    goal,
    lo,
    hi,
    clear,
    rng,
    iterations=200,
    step=0.32,
    goal_bias=0.16,
    *,
    method="shortcut",
):
    """Euclidean cost, near-neighbour parent choice, rewiring and descendant cost updates.

    clear(a,b) must check endpoints and the full sampled edge in the same static world.
    The straight line is globally shortest when it is admissible.
    """
    if method not in ("rrt", "star", "shortcut"):
        raise ValueError("Unknown tree search method")
    start, goal, lo, hi = [np.asarray(x, dtype=float) for x in (start, goal, lo, hi)]
    if (
        start.ndim != 1
        or start.size == 0
        or any(x.shape != start.shape for x in (goal, lo, hi))
        or not np.isfinite([start, goal, lo, hi]).all()
        or np.any(lo >= hi)
        or step <= 0
        or iterations < 0
        or not 0 <= goal_bias <= 1
    ):
        raise ValueError("Invalid RRT* parameters")
    if any(np.any(q < lo) or np.any(q > hi) or not clear(q, q) for q in (start, goal)):
        return Search([], 0, 0, None, None)
    distance = float(np.linalg.norm(goal - start))
    if clear(start, goal):
        return Search([start, goal], 2, 0, distance, distance)
    nodes = [start]
    parents = [-1]
    children = [set()]
    costs = [0.0]
    goals = {}
    first = None
    rewires = 0
    for _ in range(iterations):
        sample = goal if rng.random() < goal_bias else rng.uniform(lo, hi)
        arr = np.asarray(nodes)
        distances = np.linalg.norm(arr - sample, axis=1)
        near = int(distances.argmin())
        if distances[near] < 1e-9:
            continue
        q = nodes[near] + (sample - nodes[near]) * min(1.0, step / distances[near])
        d = np.linalg.norm(arr - q, axis=1)
        n = len(nodes) + 1
        radius = min(2.5 * step, 5 * step * (math.log(n) / n) ** (1 / len(q)))
        neighbors = set(np.flatnonzero(d <= radius).tolist()) | {near}
        if method == "rrt":
            neighbors = {near}
        ordered = sorted(neighbors, key=lambda i: (costs[i] + d[i], i))
        parent = next((i for i in ordered if clear(nodes[i], q)), None)
        if parent is None:
            continue
        idx = len(nodes)
        nodes.append(q)
        parents.append(parent)
        costs.append(float(costs[parent] + d[parent]))
        children.append(set())
        children[parent].add(idx)
        for i in sorted(neighbors):
            delta = float(costs[idx] + d[i] - costs[i])
            if delta >= -1e-9 or not clear(q, nodes[i]):
                continue
            # Along any ancestor chain costs are monotone, so a lower cost rules out a cycle.
            children[parents[i]].remove(i)
            parents[i] = idx
            children[idx].add(i)
            pending = [i]
            while pending:
                child = pending.pop()
                costs[child] += delta
                pending.extend(children[child])
            rewires += 1
        tail = float(np.linalg.norm(q - goal))
        if tail <= 2 * step and clear(q, goal):
            goals[idx] = tail
            if first is None:
                first = costs[idx] + tail
                if method == "rrt":
                    break
    if not goals:
        return Search([], len(nodes), rewires, None, None)
    i = min(goals, key=lambda j: costs[j] + goals[j])
    path = [goal]
    while i != -1:
        if np.linalg.norm(nodes[i] - path[-1]) > 1e-10:
            path.append(nodes[i])
        i = parents[i]
    path.reverse()
    if method == "shortcut":
        path = shortcut(path, clear)
    return Search(path, len(nodes), rewires, first, length(path))
