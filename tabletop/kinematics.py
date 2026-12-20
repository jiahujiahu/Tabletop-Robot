"""Inverse kinematics and the collision checks shared with the push planner."""

import math

import numpy as np
import pybullet as p

from .scene import HOME_Q, tcp

POS_TOL = 0.018
ROT_TOL = 0.22


def orientation_error(a, b):
    return 2 * math.acos(float(np.clip(abs(np.dot(a, b)), 0, 1)))


def limits(robot):
    a = np.asarray([p.getJointInfo(robot, j)[8:10] for j in range(7)])
    return a[:, 0], a[:, 1]


def reset_arm(robot, q):
    for j, a in enumerate(q):
        p.resetJointState(robot, j, float(a))


def blocked(robot, table, obstacles, body=None, allow_fingers=False):
    p.performCollisionDetection()
    if any(c[3] >= 3 for c in p.getClosestPoints(robot, table, 0.001)):
        return True
    if any(p.getClosestPoints(robot, o, 0.001) for o in obstacles):
        return True
    if body is not None:
        if any(
            not allow_fingers or c[3] not in (9, 10)
            for c in p.getClosestPoints(robot, body, 0.0)
        ):
            return True
    return False


def solve_waypoint(
    robot,
    position,
    orientation,
    start,
    table,
    obstacles,
    body=None,
    allow_fingers=False,
    rng=None,
    attempts=5,
):
    """Search IK branches in a saved state, validate FK and interpolated joint path.
    No state reset is used for actual execution. Self-collision is not exhaustive.
    """
    rng = np.random.default_rng(0) if rng is None else rng
    lo, hi = limits(robot)
    start = np.asarray(start)
    state = p.saveState()
    fingers = [p.getJointState(robot, j)[0] for j in (9, 10)]
    lower = [*lo, 0.0, 0.0]
    upper = [*hi, 0.04, 0.04]
    best = None
    cost = float("inf")
    try:
        seeds = [start, np.asarray(HOME_Q)] + [
            rng.uniform(lo, hi) for _ in range(max(0, attempts - 2))
        ]
        for seed in seeds[:attempts]:
            reset_arm(robot, seed)
            kwargs = dict(maxNumIterations=1000, residualThreshold=1e-6)
            if orientation is not None:
                kwargs["targetOrientation"] = orientation
            for use_limits in (True, False):
                reset_arm(robot, seed)
                extra = (
                    dict(
                        lowerLimits=lower,
                        upperLimits=upper,
                        jointRanges=(np.asarray(upper) - lower).tolist(),
                        restPoses=[*seed, *fingers],
                    )
                    if use_limits
                    else {}
                )
                try:
                    angles = p.calculateInverseKinematics(
                        robot, 11, list(position), **kwargs, **extra
                    )
                except p.error:
                    continue
                q = np.asarray(angles[:7])
                if (
                    len(q) != 7
                    or not np.all(np.isfinite(q))
                    or np.any(q < lo)
                    or np.any(q > hi)
                ):
                    continue
                reset_arm(robot, q)
                pos, ori = tcp(robot)
                pe = np.linalg.norm(np.asarray(pos) - position)
                re = (
                    orientation_error(ori, orientation)
                    if orientation is not None
                    else 0.0
                )
                if pe > POS_TOL or re > ROT_TOL:
                    continue
                n = max(2, int(np.ceil(np.max(np.abs(q - start)) / 0.045)))
                ok = True
                for t in np.linspace(0, 1, n + 1):
                    reset_arm(robot, start + t * (q - start))
                    if blocked(robot, table, obstacles, body, allow_fingers):
                        ok = False
                        break
                if ok:
                    c = float(np.linalg.norm(q - start)) + 5 * float(pe) + float(re)
                    if c < cost:
                        best = q.copy()
                        cost = c
                    if np.linalg.norm(q - start) < 0.9:
                        break
            if best is not None and np.linalg.norm(best - start) < 0.9:
                break
        return best
    finally:
        p.restoreState(state)
        p.removeState(state)


def checked_joint_edge(robot, table, obstacles, a, b, body=None):
    """Check actual robot collision shapes along a joint edge without moving physics."""
    state = p.saveState()
    try:
        n = max(2, int(np.ceil(np.max(np.abs(np.asarray(b) - a)) / 0.035)))
        for t in np.linspace(0, 1, n + 1):
            reset_arm(robot, np.asarray(a) + t * (np.asarray(b) - a))
            if blocked(robot, table, obstacles, body):
                return False
        return True
    finally:
        p.restoreState(state)
        p.removeState(state)
