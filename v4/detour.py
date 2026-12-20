"""Standalone motor test with a known static obstacle in the swept volume of a cup."""

import argparse
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

import torch

from .config import ROOT, Abort, Settings, cases
from .episode import initial, loop
from .experiments import digest
from .policy import Policy
from .records import write_json
from .world import World, p, v

# Fixed at the approximate midpoint of an unobstructed reference transfer.
# This is a known planning fixture, not a fourth class for the detector.
POINT = (0.61882, -0.0023651, 0.75316)
RADIUS = 0.014


class FixtureWorld(World):
    """Record the actual motor trajectory without modifying the commands."""

    def move(self, q, settle=300):
        super().move(q, settle)
        if self.stage == "carry":
            poses = self.log.setdefault("carry_waypoints", [])
            poses.append(
                dict(
                    commanded=q.tolist(),
                    measured=v.joint_positions(self.robot).tolist(),
                    object_xyz=p.getBasePositionAndOrientation(self.body)[0],
                )
            )
            self.capture(f"carry_{len(poses)}")


def exercise(model, out, iterations=160):
    case = next(cases([1076], 1, ["cup"], ["single"]))
    policy = Policy("geometry")
    config = Settings(pool=1, rrt_iterations=iterations, image_log=True)
    log = initial(case, policy)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    log["fixture"] = dict(center=POINT, radius_m=RADIUS, settings=asdict(config))
    w = FixtureWorld(case, config, model, log, dest)
    try:
        with w:
            sphere = p.createCollisionShape(p.GEOM_SPHERE, radius=RADIUS)
            visual = p.createVisualShape(
                p.GEOM_SPHERE, radius=RADIUS, rgbaColor=[0.9, 0.4, 0.1, 1]
            )
            w.obstacles.append(
                p.createMultiBody(
                    baseMass=0,
                    baseCollisionShapeIndex=sphere,
                    baseVisualShapeIndex=visual,
                    basePosition=POINT,
                )
            )
            loop(w, policy)
    except Abort as exc:
        log["error"] = str(exc)
        w.event("abort", reason=str(exc))
    log.update(
        stage=w.stage,
        status="complete",
        first_attempt_success=log["success"] and log["attempts"] == 1,
        recovered_success=log["success"] and log["attempts"] > 1,
    )
    return log


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path)
    parser.add_argument("--iterations", type=int, default=160)
    parser.add_argument(
        "--weights", type=Path, default=ROOT / "mie1075_results/detect/weights/best.pt"
    )
    args = parser.parse_args()
    out = args.out or ROOT / "outputs/v4" / datetime.now().strftime(
        "detour_%Y%m%d_%H%M%S_%f"
    )
    torch.set_num_threads(1)
    data = exercise(v.YOLO(str(args.weights)), out, args.iterations)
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
