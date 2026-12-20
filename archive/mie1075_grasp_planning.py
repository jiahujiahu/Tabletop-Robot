"""Experimental top/side grasp approach planning in the MIE1075 scene.

This module estimates the requested object's position from YOLO + depth,
checks kinematic approach candidates, and searches for a collision-free
joint-space route to a pre-grasp pose. It does not execute a side grasp;
the verified placement workflow remains in mie1075_batch_trials.py.

Colab example:
  !python /content/mie1075_grasp_planning.py --object box --weights /content/best.pt
"""

import argparse
import json
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p
from ultralytics import YOLO

import mie1075_batch_trials as batch
from mie1075_live_demo import choose_scene
from mie1075_make_dataset import CLASSES, H, SPECS, TABLE_Z, W, render, unproject


def collision_free(robot, table, joints):
    for j, value in enumerate(joints):
        p.resetJointState(robot, j, float(value))
    p.performCollisionDetection()
    # The fixed robot pedestal may touch the table; check movable arm and jaws.
    contacts = p.getClosestPoints(robot, table, distance=0.002)
    return not any(c[3] >= 3 for c in contacts)


def edge_free(robot, table, start, goal, joint_step=0.09):
    n = max(2, int(np.ceil(np.max(np.abs(goal - start)) / joint_step)))
    return all(collision_free(robot, table, start + t * (goal - start))
               for t in np.linspace(0, 1, n + 1))


def rrt(robot, table, start, goal, lower, upper, rng, max_nodes=700):
    """Joint-space RRT to a collision-free pre-grasp configuration."""
    if not collision_free(robot, table, start) or not collision_free(robot, table, goal):
        return None
    if edge_free(robot, table, start, goal):
        return [start.tolist(), goal.tolist()]
    nodes = [start]
    parent = [-1]
    for _ in range(max_nodes):
        sample = goal if rng.random() < 0.15 else rng.uniform(lower, upper)
        closest = int(np.argmin([np.linalg.norm(q - sample) for q in nodes]))
        direction = sample - nodes[closest]
        distance = float(np.linalg.norm(direction))
        if distance < 1e-9:
            continue
        new = np.clip(nodes[closest] + direction * min(0.30 / distance, 1),
                      lower, upper)
        if not edge_free(robot, table, nodes[closest], new):
            continue
        nodes.append(new)
        parent.append(closest)
        if np.linalg.norm(goal - new) <= 0.45 and edge_free(robot, table, new, goal):
            nodes.append(goal)
            parent.append(len(nodes) - 2)
            route = []
            node = len(nodes) - 1
            while node != -1:
                route.append(nodes[node].tolist())
                node = parent[node]
            return list(reversed(route))
    return None


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", choices=CLASSES, required=True)
    ap.add_argument("--trial", type=int, default=1)
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--out", type=Path, default=Path("mie1075_planning.json"))
    args = ap.parse_args()
    if not 1 <= args.trial <= 10:
        ap.error("--trial must be 1..10")
    model = YOLO(str(batch.find_weights(args.weights)))
    x, y, yaw, camera_seed = choose_scene(args.seed, args.object, args.trial)
    table, robot, _ = batch.scene(args.object, x, y, yaw)
    try:
        rgb, _, depth, view, projection = render(
            np.random.default_rng(camera_seed), return_camera=True)
        boxes = model.predict(Image.fromarray(rgb), imgsz=320,
                              conf=0.25, verbose=False)[0].boxes
        matching = [b for b in boxes
                    if model.names[int(b.cls.item())] == args.object]
        if not matching:
            raise RuntimeError(f"No detection for {args.object}")
        best = max(matching, key=lambda b: float(b.conf.item()))
        x1, y1, x2, y2 = best.xyxy[0].cpu().numpy()
        u = int(np.clip((x1 + x2) / 2, 0, W - 1))
        v = int(np.clip((y1 + y2) / 2, 0, H - 1))
        world = unproject(u, v, depth[v, u], view, projection)
        if args.object == "box":
            center = batch.box_top_center((x1, y1, x2, y2),
                                          depth, view, projection)
            if center is not None:
                world[:2] = center
        radius, height = SPECS[args.object][1:3]
        center_z = TABLE_Z + height / 2 + 0.004
        # Candidate pre-grasp poses, leaving clearance before contact.
        candidates = {
            "top": ([float(world[0]), float(world[1]), center_z + 0.14],
                    p.getQuaternionFromEuler((math.pi, 0, 0))),
            "side": ([float(world[0] + radius + 0.12), float(world[1]),
                      center_z + 0.045],
                     p.getQuaternionFromEuler((math.pi / 2, 0, 0))),
        }
        lower, upper = [], []
        for j in range(7):
            info = p.getJointInfo(robot, j)
            lower.append(info[8] if info[8] < info[9] else -math.pi)
            upper.append(info[9] if info[8] < info[9] else math.pi)
        lower, upper = np.asarray(lower), np.asarray(upper)
        start = np.asarray(batch.HOME_Q)
        state = p.saveState()
        report = {"object": args.object, "trial": args.trial,
                  "estimated_center_xy": world[:2].tolist(), "candidates": {}}
        for label, (position, orientation) in candidates.items():
            p.restoreState(state)
            ik = np.asarray(p.calculateInverseKinematics(
                robot, 11, position, targetOrientation=orientation,
                maxNumIterations=1000, residualThreshold=1e-6)[:7])
            in_limits = bool(np.all(ik >= lower) and np.all(ik <= upper))
            reachable = False
            route = None
            if in_limits:
                for j, value in enumerate(ik):
                    p.resetJointState(robot, j, float(value))
                actual = np.asarray(p.getLinkState(
                    robot, 11, computeForwardKinematics=True)[4])
                reachable = bool(np.linalg.norm(actual - position) <= 0.035)
            if reachable:
                route = rrt(robot, table, start, ik, lower, upper,
                            np.random.default_rng(args.seed + (label == "side")))
            report["candidates"][label] = {
                "pregrasp_xyz": position, "reachable": reachable,
                "collision_free_approach": route is not None,
                "joint_waypoints": route,
            }
        p.removeState(state)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(report, indent=2), encoding="utf-8")
        for label, result in report["candidates"].items():
            print(label, "reachable:", result["reachable"],
                  "collision-free approach:", result["collision_free_approach"])
        print("Planning report:", args.out)
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
