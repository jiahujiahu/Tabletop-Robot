"""Candidate approach poses and swept-volume checks for an 8 cm push."""

import json
import math

import numpy as np
import pybullet as p

from .kinematics import blocked, reset_arm, solve_waypoint
from .scene import SPECS, TABLE_Z, joint_positions, radius

PUSH_DISTANCE = 0.08


def segment_distance(a, b, c):
    a, b, c = map(lambda v: np.asarray(v, dtype=float), (a, b, c))
    d = b - a
    t = float(np.clip(np.dot(c - a, d) / max(np.dot(d, d), 1e-12), 0, 1))
    return float(np.linalg.norm(c - (a + t * d)))


def grasp_clearance(name, xy, others):
    return min(
        (
            float(np.linalg.norm(np.asarray(xy) - o["xy"]))
            - radius(name)
            - radius(o["name"])
            for o in others
        ),
        default=float("inf"),
    )


def push_is_clear(name, xy, goal, others):
    # A conservative centerline check, not a proof that the tool path is safe.
    return bool(
        0.39 <= goal[0] <= 0.74
        and -0.23 <= goal[1] <= 0.20
        and all(
            segment_distance(xy, goal, o["xy"])
            >= radius(name) + radius(o["name"]) + 0.002
            for o in others
        )
    )


def push_directions(name, xy, others):
    """Rank candidate 8 cm strokes using visible geometry, before robot-path checks."""
    xy = np.asarray(xy, dtype=float)
    candidates = []
    for deg in (0, -20, 20, -40, 40, -60, 60, -90, 90, 180):
        a = math.radians(deg)
        d = np.array([math.cos(a), math.sin(a)])
        goal = xy + PUSH_DISTANCE * d
        if (
            push_is_clear(name, xy, goal, others)
            and grasp_clearance(name, goal, others) >= 0.018
        ):
            # Prefer the original +X direction when it opens sufficient space.
            score = abs(deg) * 0.001 - max(
                0.0, min(grasp_clearance(name, goal, others), 0.15)
            )
            candidates.append((score, deg, d))
    return [
        (deg, d) for _, deg, d in sorted(candidates, key=lambda v: (v[1] != 0, v[0]))
    ]


def side_candidates(xy, name):
    """Cylinder candidates put the TCP nearer the object centre, not always 25 mm outside.
    The signed axial offset is measured from the centre opposite the approach direction.
    Each cylinder candidate must subsequently pass a simulator finger-contact preview.
    """
    center = np.array([*xy, TABLE_Z + SPECS[name][2] / 2 + 0.004])
    phi = math.atan2(center[1], center[0])
    # Keep the successful box's old candidate first. For cylinders, test central TCP first.
    offsets = (
        (0.025, 0.010, 0.0, -0.008)
        if name == "box"
        else (0.0, 0.010, -0.008, 0.018, 0.025)
    )
    heights = (0.014, 0.006, -0.004) if name == "box" else (0.0, 0.010, 0.018)
    for offset in offsets:
        for dz in heights:
            for delta in (
                0,
                math.pi / 4,
                -math.pi / 4,
                math.pi / 2,
                -math.pi / 2,
                math.pi,
            ):
                a = phi + delta
                d = np.array([math.cos(a), math.sin(a), 0.0])
                for roll in (0.0, math.pi):
                    q = p.getQuaternionFromEuler((0, math.pi / 2, a))
                    q = p.multiplyTransforms(
                        [0, 0, 0], q, [0, 0, 0], p.getQuaternionFromEuler((0, 0, roll))
                    )[1]
                    g = center + [0, 0, dz] - offset * d
                    pre = g - 0.065 * d
                    initial = pre - 0.025 * d + [0, 0, 0.075]
                    yield dict(
                        azimuth=a,
                        roll=roll,
                        direction=d,
                        orientation=q,
                        orientations=[q] * 3,
                        axial_offset_m=offset,
                        height_offset_m=dz,
                        poses=[initial, pre, g],
                    )


def top_candidates(xy, name):
    h = SPECS[name][2]
    # Original fixed candidate first, then lower approach and alternate wrist yaw.
    settings = [(0.0, 0.025, 0.14, 0.07, False)]
    for high, mid, free in (
        (0.10, 0.05, True),
        (0.09, 0.045, False),
        (0.13, 0.055, True),
    ):
        for yaw in (0.0, math.pi / 2, -math.pi / 2, math.pi):
            for off in (0.025, 0.012):
                settings.append((yaw, off, high, mid, free))
    for yaw, off, high, mid, free in settings:
        q = p.getQuaternionFromEuler((math.pi, 0, yaw))
        g = np.array([*xy, TABLE_Z + h / 2 + off])
        yield dict(
            azimuth=None,
            roll=yaw,
            direction=np.array([0.0, 0.0, -1.0]),
            orientation=q,
            orientations=[None if free else q, q, q],
            axial_offset_m=off,
            height_offset_m=off,
            poses=[g + [0, 0, high], g + [0, 0, mid], g],
        )


def stroke_proxy_clear(robot, table, body, obstacles, a, b, xy, d, s0, s1, orn):
    """Swept robot + predicted box proxy; permits deliberate contact with hand/fingers only.
    Proxy displacement is an approximation, not dynamics simulation. Always restores state.
    """
    state = p.saveState()
    try:
        n = max(3, int(np.ceil(np.max(np.abs(np.asarray(b) - a)) / 0.025)))
        z = TABLE_Z + SPECS["box"][2] / 2 + 0.004
        for t in np.linspace(0, 1, n + 1):
            reset_arm(robot, np.asarray(a) + t * (np.asarray(b) - a))
            shift = max(0.0, (1 - t) * s0 + t * s1 - 0.05)
            p.resetBasePositionAndOrientation(body, [*(xy + shift * d), z], orn)
            p.performCollisionDetection()
            if blocked(robot, table, obstacles):
                return False
            if any(p.getClosestPoints(body, o, 0.001) for o in obstacles):
                return False
            if any(
                c[3] not in (8, 9, 10) for c in p.getClosestPoints(robot, body, 0.0)
            ):
                return False
        return True
    finally:
        p.restoreState(state)
        p.removeState(state)


def plan_push(robot, table, body, obstacles, xy, others, rng, rec):
    """Try bounded directions and wrist orientations with a CLOSED gripper geometry.
    Plan each candidate before any real stroke. Actual object pose is not used to pick the direction.
    """
    z = TABLE_Z + SPECS["box"][2] / 2 + 0.025
    initial = joint_positions(robot)
    rejected = {}
    count = 0
    xy = np.asarray(xy, dtype=float)

    def reject(k):
        rejected[k] = rejected.get(k, 0) + 1

    for deg, d in push_directions("box", xy, others):
        # Test a narrow-hand alignment and the original orientation before other wrist rotations.
        for wrist in (math.pi / 2, 0.0, -math.pi / 2, math.pi):
            count += 1
            ori = p.getQuaternionFromEuler((math.pi, 0, math.radians(deg) + wrist))
            start = np.array([*(xy - 0.10 * d), z])
            high = start + [0, 0, 0.13]
            # At far-back approach, the actual target must not be touched.
            a = solve_waypoint(
                robot, high, ori, initial, table, obstacles, body, rng=rng, attempts=3
            )
            if a is None:
                reject("high_approach")
                continue
            b = solve_waypoint(
                robot, start, ori, a, table, obstacles, body, rng=rng, attempts=3
            )
            if b is None:
                reject("low_approach")
                continue
            route = []
            prev = b
            s0 = 0.0
            proxy_orn = p.getQuaternionFromEuler((0, 0, 0))
            for distance in np.linspace(0.01, 0.05 + PUSH_DISTANCE, 13):
                pos = start + np.array([*(distance * d), 0.0])
                q = solve_waypoint(
                    robot, pos, ori, prev, table, obstacles, rng=rng, attempts=2
                )
                if q is None:
                    reject("stroke_ik_or_robot_sweep")
                    break
                if not stroke_proxy_clear(
                    robot,
                    table,
                    body,
                    obstacles,
                    prev,
                    q,
                    xy,
                    d,
                    s0,
                    distance,
                    proxy_orn,
                ):
                    reject("stroke_proxy_collision")
                    break
                route.append(q)
                prev = q
                s0 = distance
            if len(route) != 13:
                continue
            rec["push_candidate_count"] = count
            rec["push_plan_rejections"] = json.dumps(rejected, sort_keys=True)
            return dict(
                approach=[a, b],
                stroke=route,
                direction=d,
                angle=deg,
                wrist=wrist,
                orientation=ori,
                goal=xy + PUSH_DISTANCE * d,
            )
    rec["push_candidate_count"] = count
    rec["push_plan_rejections"] = json.dumps(rejected, sort_keys=True)
    return None
