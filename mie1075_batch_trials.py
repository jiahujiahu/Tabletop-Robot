"""Evaluate the trained MIE1075 model on new randomized PyBullet scenes.

Place this file beside mie1075_make_dataset.py. This script does not train or
generate a new image dataset. It creates a fresh physics scene for each trial.

Colab: !python mie1075_batch_trials.py --trials 10
Optional: --weights /content/mie1075_results/detect/weights/best.pt
"""

import argparse
import csv
import math
from pathlib import Path

import numpy as np
from PIL import Image
import pybullet as p
import pybullet_data
from ultralytics import YOLO

from mie1075_make_dataset import (
    CLASSES, H, SPECS, TABLE_Z, W, create_target, render, unproject,
)

HOME_Q = (0, -0.5, 0, -2.0, 0, 1.5, 0.8)
GRASP_ORIENTATION = p.getQuaternionFromEuler((math.pi, 0, 0))
DEST_XY = np.array((0.70, 0.10))
SUCCESS_TOLERANCE = 0.04  # metres; same as the notebook


def find_weights(given):
    if given:
        path = Path(given).expanduser().resolve()
        if not path.is_file():
            raise FileNotFoundError(path)
        return path
    base = Path.cwd()
    choices = [base / "mie1075_results/detect/weights/best.pt"]
    choices += list((base / "mie1075_runs").glob(
        "*/mie1075_results/detect/weights/best.pt"))
    choices = [path for path in choices if path.is_file()]
    if not choices:
        raise FileNotFoundError("No best.pt found. Use --weights /path/to/best.pt")
    return max(choices, key=lambda path: path.stat().st_mtime)


def steps(n):
    for _ in range(n):
        p.stepSimulation()


def arm_to(robot, position, orientation=None, force=200, duration=2400):
    kwargs = {"maxNumIterations": 1000, "residualThreshold": 1e-6}
    if orientation is not None:
        kwargs["targetOrientation"] = orientation
    angles = p.calculateInverseKinematics(robot, 11, list(position), **kwargs)
    for joint, angle in enumerate(angles[:7]):
        p.setJointMotorControl2(robot, joint, p.POSITION_CONTROL,
                                targetPosition=float(angle), force=force)
    steps(duration)
    actual = np.array(p.getLinkState(robot, 11, computeForwardKinematics=True)[4])
    error = np.linalg.norm(actual - np.array(position))
    if error > 0.035:
        raise RuntimeError(f"IK target not reached (error {error:.3f} m)")
    return actual


def fingers(robot, opening, duration):
    for joint in (9, 10):
        p.setJointMotorControl2(robot, joint, p.POSITION_CONTROL,
                                targetPosition=opening, force=20)
    steps(duration)


def finger_contacts(robot, body):
    return {c[3] for c in p.getContactPoints(bodyA=robot, bodyB=body)} & {9, 10}


def box_top_center(bounds, depth, view, projection):
    """Estimate the box center using only top-face RGB-D points in its detection."""
    x1, y1, x2, y2 = bounds
    top_z = TABLE_Z + SPECS["box"][2] + 0.004
    points = []
    for v in range(max(0, int(y1) + 2), min(H, int(y2) - 1), 3):
        for u in range(max(0, int(x1) + 2), min(W, int(x2) - 1), 3):
            if not 0 < depth[v, u] < 1:
                continue
            xyz = unproject(u, v, depth[v, u], view, projection)
            if abs(xyz[2] - top_z) < 0.007:
                points.append(xyz[:2])
    if len(points) < 15:
        return None
    points = np.asarray(points)
    span = np.ptp(points, axis=0)
    # Reject incomplete top faces and unrelated surfaces inside the box.
    if np.any(span < 0.045) or np.any(span > 0.12):
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    return (low + high) / 2


def scene(name, x, y, yaw):
    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet could not start")
    p.setGravity(0, 0, -9.81)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    table_col = p.createCollisionShape(p.GEOM_BOX,
                                       halfExtents=(0.52, 0.47, TABLE_Z / 2))
    table_vis = p.createVisualShape(p.GEOM_BOX,
                                    halfExtents=(0.52, 0.47, TABLE_Z / 2),
                                    rgbaColor=(0.7, 0.7, 0.7, 1))
    table = p.createMultiBody(0, table_col, table_vis,
                              basePosition=(0.48, 0.05, TABLE_Z / 2))
    robot = p.loadURDF("franka_panda/panda.urdf", (0, 0, TABLE_Z), useFixedBase=True)
    for joint, angle in enumerate(HOME_Q):
        p.resetJointState(robot, joint, angle)
    for joint in (9, 10):
        p.resetJointState(robot, joint, 0.04)
    body = create_target(name, x, y, yaw)
    return table, robot, body


def trial(model, name, x, y, yaw, camera_seed, snapshot=None):
    """Return one recorded outcome; object ground truth is used for scoring only."""
    record = {
        "object": name, "start_x": round(x, 4), "start_y": round(y, 4),
        "yaw_rad": round(yaw, 4), "camera_seed": camera_seed,
        "predicted_class": "", "confidence": "", "localization_xy_error_m": "",
        "lifted": False, "transported": False, "final_xy_error_m": "",
        "on_table": False, "released": False, "success": False, "error": "",
        "stage": "scene", "grasp_xy_error_m": "", "transport_xy_error_m": "",
        "placement_xy_error_m": "", "grasp_contacts": "",
        "pre_release_bottom_clearance_m": "", "post_open_xy_error_m": "",
        "localization_method": "bbox_center_depth",
    }
    table = robot = body = None
    try:
        table, robot, body = scene(name, x, y, yaw)
        record["stage"] = "detect"
        rgb, _, depth, view, projection = render(
            np.random.default_rng(camera_seed), return_camera=True)
        result = model.predict(Image.fromarray(rgb), imgsz=320,
                               conf=0.25, verbose=False)[0]
        detections = list(result.boxes)
        if not detections:
            raise RuntimeError("No object detected")
        top = max(detections, key=lambda b: float(b.conf.item()))
        record["predicted_class"] = model.names[int(top.cls.item())]
        record["confidence"] = round(float(top.conf.item()), 4)
        matching = [b for b in detections
                    if model.names[int(b.cls.item())] == name]
        if not matching:
            raise RuntimeError("Requested class not detected")
        best = max(matching, key=lambda b: float(b.conf.item()))
        x1, y1, x2, y2 = best.xyxy[0].cpu().numpy()
        u = int(np.clip((x1 + x2) / 2, 0, W - 1))
        v = int(np.clip((y1 + y2) / 2, 0, H - 1))
        world = unproject(u, v, depth[v, u], view, projection)
        if name == "box":
            center = box_top_center((x1, y1, x2, y2), depth, view, projection)
            if center is not None:
                world[:2] = center
                record["localization_method"] = "top_face_rgbd"
        record["localization_xy_error_m"] = round(float(np.linalg.norm(
            world[:2] - np.array([x, y]))), 4)

        record["stage"] = "approach"
        height = SPECS[name][2]
        initial = [float(world[0]), float(world[1]), float(world[2] + 0.12)]
        arm_to(robot, initial)
        approach = [float(world[0]), float(world[1]), float(world[2] + 0.05)]
        arm_to(robot, approach, GRASP_ORIENTATION)
        fingers(robot, 0.04, 240)

        record["stage"] = "grasp"
        grasp = [float(world[0]), float(world[1]), TABLE_Z + height / 2 + 0.025]
        arm_to(robot, grasp, GRASP_ORIENTATION)
        p.changeDynamics(body, -1, mass=0.1)
        fingers(robot, 0.0, 240)
        record["grasp_contacts"] = len(finger_contacts(robot, body))
        record["grasp_xy_error_m"] = round(float(np.linalg.norm(
            np.asarray(p.getBasePositionAndOrientation(body)[0][:2]) -
            np.asarray(grasp[:2]))), 4)
        if finger_contacts(robot, body) != {9, 10}:
            raise RuntimeError("Both fingers did not contact the object")

        record["stage"] = "lift"
        lift = [grasp[0], grasp[1], grasp[2] + 0.05]
        arm_to(robot, lift, GRASP_ORIENTATION)
        held_xyz = p.getBasePositionAndOrientation(body)[0]
        record["lifted"] = (held_xyz[2] > TABLE_Z + height / 2 + 0.025
                            and finger_contacts(robot, body) == {9, 10})
        if not record["lifted"]:
            raise RuntimeError("Object slipped during lifting")

        start_q = np.array([p.getJointState(robot, j)[0] for j in range(7)])
        start_gripper = np.array(p.getLinkState(
            robot, 11, computeForwardKinematics=True)[4])
        carry_target = np.array([DEST_XY[0], DEST_XY[1], start_gripper[2]])
        goal_q = np.array(p.calculateInverseKinematics(
            robot, 11, carry_target.tolist(),
            targetOrientation=GRASP_ORIENTATION,
            maxNumIterations=1000, residualThreshold=1e-6)[:7])
        # Keep the lifted height and interpolate the arm joints gradually.
        record["stage"] = "transport"
        for fraction in np.linspace(0.05, 1.0, 20):
            q = (1.0 - fraction) * start_q + fraction * goal_q
            for joint, angle in enumerate(q):
                p.setJointMotorControl2(robot, joint, p.POSITION_CONTROL,
                                        targetPosition=float(angle), force=80)
            steps(120)
            held_xyz = p.getBasePositionAndOrientation(body)[0]
            if held_xyz[2] < TABLE_Z + height / 2 + 0.015:
                raise RuntimeError(f"Object slipped in transport at {fraction:.0%}")
        record["transport_xy_error_m"] = round(float(np.linalg.norm(
            np.asarray(held_xyz[:2]) - DEST_XY)), 4)
        record["transported"] = finger_contacts(robot, body) == {9, 10}
        if not record["transported"]:
            raise RuntimeError("Grip lost during transport")

        # Measure the actual held offset: the arm link is above the bottle's
        # center. A fixed TCP height can drive its bottom into the tabletop.
        tcp_z = p.getLinkState(robot, 11, computeForwardKinematics=True)[4][2]
        object_z = p.getBasePositionAndOrientation(body)[0][2]
        held_z_offset = tcp_z - object_z
        destination_center = np.array([DEST_XY[0], DEST_XY[1],
                                       TABLE_Z + height / 2])
        record["stage"] = "placement"
        # Release the rigid object 12 mm above the table so it can settle
        # under gravity without starting in collision with the tabletop.
        placement = destination_center + np.array([0, 0, held_z_offset + 0.012])
        arm_to(robot, placement, GRASP_ORIENTATION)
        pre_release = np.asarray(p.getBasePositionAndOrientation(body)[0])
        record["placement_xy_error_m"] = round(float(np.linalg.norm(
            pre_release[:2] - DEST_XY)), 4)
        clearance = float(pre_release[2] - height / 2 - TABLE_Z)
        record["pre_release_bottom_clearance_m"] = round(clearance, 4)
        if not (0.003 <= clearance <= 0.035):
            raise RuntimeError(f"Unsafe bottom clearance before release: {clearance:.3f} m")
        record["stage"] = "release"
        fingers(robot, 0.04, 600)
        record["post_open_xy_error_m"] = round(float(np.linalg.norm(
            np.asarray(p.getBasePositionAndOrientation(body)[0][:2]) -
            DEST_XY)), 4)
        current_gripper = np.array(p.getLinkState(
            robot, 11, computeForwardKinematics=True)[4])
        arm_to(robot, current_gripper + np.array([0, 0, 0.10]), GRASP_ORIENTATION)

        final_xyz = p.getBasePositionAndOrientation(body)[0]
        record["final_xy_error_m"] = round(float(np.linalg.norm(
            np.array(final_xyz[:2]) - DEST_XY)), 4)
        record["on_table"] = bool(p.getContactPoints(bodyA=body, bodyB=table))
        record["released"] = not bool(p.getContactPoints(bodyA=robot, bodyB=body))
        record["success"] = bool(record["final_xy_error_m"] < SUCCESS_TOLERANCE
                                 and record["on_table"] and record["released"])
        record["stage"] = "complete"
        if snapshot is not None:
            final_rgb, _, _ = render(np.random.default_rng(camera_seed))
            Image.fromarray(final_rgb).save(snapshot)
    except Exception as exc:
        record["error"] = str(exc)
    finally:
        if p.isConnected():
            p.disconnect()
    return record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--weights", type=Path)
    ap.add_argument("--trials", type=int, default=10, help="trials per class")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--objects", nargs="+", choices=CLASSES, default=CLASSES,
                    help="classes to run; scenes retain the same seed sequence")
    ap.add_argument("--out", type=Path,
                    default=Path("/content/mie1075_batch_results.csv"))
    ap.add_argument("--save-images", action="store_true")
    args = ap.parse_args()
    if args.trials < 1:
        ap.error("--trials must be at least 1")
    weights = find_weights(args.weights)
    print("Using trained weights:", weights, flush=True)
    model = YOLO(str(weights))
    args.out.parent.mkdir(parents=True, exist_ok=True)
    rng = np.random.default_rng(args.seed)
    records = []
    with args.out.open("w", newline="") as output:
        writer = None
        for name in CLASSES:
            for i in range(args.trials):
                x = float(rng.uniform(0.44, 0.62))
                y = float(rng.uniform(-0.12, 0.08))
                yaw = float(rng.uniform(-math.pi, math.pi))
                camera_seed = int(rng.integers(0, 2**31 - 1))
                if name not in args.objects:
                    continue
                snapshot = None
                if args.save_images:
                    image_dir = args.out.parent / "mie1075_trial_images"
                    image_dir.mkdir(exist_ok=True)
                    snapshot = image_dir / f"{name}_{i + 1:02d}.png"
                record = trial(model, name, x, y, yaw, camera_seed, snapshot)
                record = {"trial": i + 1, **record}
                if writer is None:
                    writer = csv.DictWriter(output, fieldnames=list(record))
                    writer.writeheader()
                writer.writerow(record)
                output.flush()
                records.append(record)
                print(f"{name} {i + 1}/{args.trials}: "
                      f"{'PASS' if record['success'] else 'FAIL'} "
                      f"stage={record['stage']} "
                      f"xy={record['final_xy_error_m']} {record['error']}", flush=True)
    print("\nSummary")
    for name in args.objects:
        group = [row for row in records if row["object"] == name]
        successes = [row for row in group if row["success"]]
        mean_error = (np.mean([row["final_xy_error_m"] for row in successes])
                      if successes else float("nan"))
        print(f"{name}: {len(successes)}/{len(group)} = "
              f"{len(successes)/len(group):.0%} success; "
              f"mean XY error among successes {mean_error:.3f} m")
    print("Saved results:", args.out)


if __name__ == "__main__":
    main()
