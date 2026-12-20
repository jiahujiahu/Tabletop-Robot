"""Shared-opening contact preview and bilateral feedback during motor execution."""

import numpy as np

from . import kinematics, scene
from .config import FINGERS, Abort, Recoverable
from .world import p, relative_pose


def set_opening(robot, width):
    for j in FINGERS:
        p.resetJointState(robot, j, float(width))


def preview(w):
    """The arm is at its predicted grasp in a temporary world.
    A single jaw command must give simultaneous, approximately opposed surfaces.
    """
    best = None
    for width in np.linspace(0.04, 0.003, 38):
        set_opening(w.robot, width)
        p.performCollisionDetection()
        if kinematics.blocked(w.robot, w.table, w.obstacles, w.body, True):
            break
        contacts = [
            p.getClosestPoints(w.robot, w.body, 0.015, linkIndexA=j) for j in FINGERS
        ]
        if not all(contacts):
            continue
        a, b = [min(group, key=lambda c: c[8]) for group in contacts]
        da, db = float(a[8]), float(b[8])
        if min(da, db) < -w.cfg.max_penetration:
            break
        if max(da, db) > 0.002:
            continue
        opposed = float(np.clip(-np.dot(a[7], b[7]), 0.0, 1.0))
        if opposed < w.cfg.min_opposition:
            continue
        quality = 0.6 * opposed + 0.4 * float(np.exp(-(abs(da) + abs(db)) / 0.009))
        if best is None or quality > best["stability"]:
            best = dict(
                width=float(width), stability=quality, opposition=opposed, gaps=[da, db]
            )
    if best:
        set_opening(w.robot, best["width"])
    return best


def forces(contacts):
    values = []
    for j in FINGERS:
        values.append(sum(max(0.0, float(c[9])) for c in contacts if c[3] == j))
    return values, min(values) / max(max(values), 1e-9)


class Hold:
    """Measure relative drift in tool coordinates, invariant to rotating the wrist."""

    def __init__(self, w):
        self.w = w
        self.initial = np.asarray(relative_pose(w.robot, w.body)[0])
        self.misses = 0
        self.peak = 0.0

    def measure(self, strict=False):
        w = self.w
        curr = np.asarray(relative_pose(w.robot, w.body)[0])
        drift = float(np.linalg.norm(curr - self.initial))
        self.peak = max(self.peak, drift)
        w.log["max_slip_m"] = max(w.log["max_slip_m"], drift)
        f, ratio = forces(p.getContactPoints(w.robot, w.body))
        both = scene.finger_contacts(w.robot, w.body) == set(FINGERS)
        balanced = min(f) >= w.cfg.force_floor and ratio >= w.cfg.min_balance
        stable = (
            both and (w.case.name != "bottle" or balanced) and drift <= w.cfg.max_slip
        )
        self.misses = 0 if stable else self.misses + 1
        if strict or (not stable and self.misses >= 3):
            widths = [float(p.getJointState(w.robot, j)[0]) for j in FINGERS]
            w.event(
                "grip_check",
                force_n=f,
                balance=ratio,
                drift_m=drift,
                openings_m=widths,
                stable=stable,
            )
        if not stable and (strict or self.misses >= 3):
            exc = Recoverable if w.stage in ("close", "test_lift") else Abort
            raise exc("Unstable grip or excessive object slip")
