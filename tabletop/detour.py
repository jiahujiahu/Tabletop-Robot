"""Standalone motor test with a known static obstacle in the swept volume of a cup."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path
from time import perf_counter

import numpy as np
import torch
from ultralytics import YOLO

from . import scene
from .config import ROOT, Abort, Settings, cases
from .episode import initial, loop
from .experiments import digest
from .policy import Policy
from .records import write_json
from .world import World, p

# Fixed at the approximate midpoint of an unobstructed reference transfer.
# This is a known planning fixture, not a fourth class for the detector.
POINT = (0.61882, -0.0023651, 0.75316)
RADIUS = 0.014


class FixtureWorld(World):
    """Record the actual motor trajectory without modifying the commands."""

    moving = False
    carry_ticks = 0

    def monitor(self):
        # A moving fixture tests the stop rule separately from static planning.
        if self.moving and self.stage == "carry":
            self.carry_ticks += 1
            marker = self.obstacles[-1]
            position = self.center_at(self.carry_ticks)
            p.resetBasePositionAndOrientation(marker, position, (0, 0, 0, 1))
            p.performCollisionDetection()
        super().monitor()
        if self.moving and self.stage == "carry":
            for body in (self.robot, self.body):
                if p.getClosestPoints(body, marker, 0.015):
                    self.event("proximity_stop", tick=self.carry_ticks, xyz=position)
                    raise Abort("Moving obstacle inside 15 mm guard")

    @staticmethod
    def center_at(tick):
        # A sphere crosses the nominal transfer lane from the far side.
        return (POINT[0], POINT[1] + max(-0.16, 0.16 - tick * 0.00014), POINT[2])

    def move(self, q, settle=300):
        if self.stage == "carry":
            start = scene.joint_positions(self.robot)
            self.log["carry_cost_rad"] += float(np.linalg.norm(q - start))
        super().move(q, settle)
        if self.stage == "carry":
            poses = self.log.setdefault("carry_waypoints", [])
            poses.append(
                dict(
                    commanded=q.tolist(),
                    measured=scene.joint_positions(self.robot).tolist(),
                    object_xyz=p.getBasePositionAndOrientation(self.body)[0],
                )
            )
            self.capture(f"carry_{len(poses)}")


def exercise(
    model,
    out,
    iterations=160,
    *,
    planner="shortcut",
    radius=RADIUS,
    moving=False,
    gif=False,
):
    case = next(cases([1076], 1, ["cup"], ["single"]))
    policy = Policy("geometry")
    if not 0.005 <= radius <= 0.04:
        raise ValueError("Fixture radius must be 5–40 mm")
    config = Settings(
        pool=1,
        rrt_iterations=iterations,
        image_log=True,
        record_gif=gif,
        planner=planner,
    )
    log = initial(case, policy)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    center = FixtureWorld.center_at(0) if moving else POINT
    log["carry_cost_rad"] = 0.0
    log["fixture"] = dict(
        center=center, radius_m=radius, moving=moving, settings=asdict(config)
    )
    w = FixtureWorld(case, config, model, log, dest)
    w.moving = moving
    try:
        with w:
            sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=radius)
            visual = p.createVisualShape(
                p.GEOM_SPHERE, radius=radius, rgbaColor=[0.9, 0.4, 0.1, 1]
            )
            w.obstacles.append(
                p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=sphere,
                    baseVisualShapeIndex=visual,
                    basePosition=center,
                )
            )
            loop(w, policy)
    except Abort as exc:
        log["error"] = str(exc)
        w.event("abort", reason=str(exc))
    log.update(
        seconds=perf_counter() - w.t0,
        stage=w.stage,
        status="complete",
        first_attempt_success=log["success"] and log["attempts"] == 1,
        recovered_success=log["success"] and log["attempts"] > 1,
    )
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--planner", choices=("direct", "rrt", "star", "shortcut"), default="shortcut"
    )
    parser.add_argument("--radius-mm", type=float, default=14)
    parser.add_argument("--moving", action="store_true")
    parser.add_argument("--gif", action="store_true")
    parser.add_argument("--out", type=Path)
    parser.add_argument("--iterations", type=int, default=160)
    parser.add_argument("--weights", type=Path, default=ROOT / "models/best.pt")
    args = parser.parse_args()
    out = args.out or ROOT / "outputs" / datetime.now().strftime(
        "detour_%Y%m%d_%H%M%S_%f"
    )
    torch.set_num_threads(1)
    data = exercise(
        YOLO(str(args.weights)),
        out,
        args.iterations,
        planner=args.planner,
        radius=args.radius_mm / 1000,
        moving=args.moving,
        gif=args.gif,
    )
    data["weights_sha256"] = digest(args.weights)
    write_json(out / "fixture.json", data)
    keys = (
        "success",
        "stage",
        "rrt_calls",
        "rrt_connected",
        "rrt_executed",
        "error_xy_m",
        "error",
    )
    print("  ".join(f"{k}={data[k]}" for k in keys if data[k] != ""))
    print(f"Log and frames: {out}")


if __name__ == "__main__":
    main()
