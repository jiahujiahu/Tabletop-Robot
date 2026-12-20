"""One isolated, motor-driven PyBullet scene per episode. One process per client."""

from contextlib import contextmanager
from dataclasses import dataclass
from time import perf_counter

import numpy as np
import pybullet as p
from PIL import Image

from . import candidates, kinematics, scene, vision
from .config import FINGERS, MIN_IOU, MIN_VISUAL_PUSH, Abort
from .policy import State


@contextmanager
def snapshot():
    """Only planning code is allowed to reset bodies in this transaction."""
    state = p.saveState()
    try:
        yield
    finally:
        try:
            p.restoreState(state)
        finally:
            p.removeState(state)


@dataclass
class View:
    xy: np.ndarray
    others: list
    confidence: float
    gap: float

    def state(self, world):
        return State(
            world.case.name,
            len(self.others),
            self.confidence,
            self.gap,
            world.log["push_verified"],
            world.log["retries"] > 0,
        )


def relative_pose(robot, body):
    return p.multiplyTransforms(
        *p.invertTransform(*scene.tcp(robot)), *p.getBasePositionAndOrientation(body)
    )


class World:
    def __init__(self, case, cfg, model, log, images=None):
        self.case, self.cfg, self.model, self.log = case, cfg, model, log
        self.images = images
        self.obstacles = []
        self.other_names = []
        self.replay = None
        self.t0 = perf_counter()
        self.stage = "scene"
        self.view_index = 0
        self.check_hold = None

    def event(self, kind, **data):
        self.log["events"].append(
            dict(
                t=round(perf_counter() - self.t0, 5),
                event=kind,
                stage=self.stage,
                **data,
            )
        )

    def __enter__(self):
        if p.isConnected():
            raise RuntimeError("Run each trial in its own free PyBullet process")
        try:
            c = self.case
            self.table, self.robot, self.body = scene.build(
                c.name, c.x, c.y, c.yaw, variant=self.cfg.shape_variant
            )
            # Couple only the two opposed finger slides. The target remains a free
            # rigid body and is held solely by motor forces and contact friction.
            gear = p.createConstraint(
                self.robot,
                9,
                self.robot,
                10,
                p.JOINT_GEAR,
                [1, 0, 0],
                [0, 0, 0],
                [0, 0, 0],
            )
            p.changeConstraint(gear, gearRatio=-1, erp=0.1, maxForce=50)
            if c.layout == "multi":
                self.obstacles = scene.add_distractors(c.name, c.x, c.y, 2, c.camera)
                self.other_names = [n for n in scene.CLASSES if n != c.name]
            elif c.adaptive:
                self.obstacles = [
                    scene.create_target("bottle", c.x, c.y + c.offset, 0.0)
                ]
                self.other_names = ["bottle"]
            if c.randomized:
                p.changeDynamics(self.body, -1, lateralFriction=c.friction)
            self.log["obstacles"] = [
                dict(name=n, position=list(p.getBasePositionAndOrientation(o)[0]))
                for n, o in zip(self.other_names, self.obstacles, strict=False)
            ]
            for j, a in enumerate(scene.joint_positions(self.robot)):
                p.setJointMotorControl2(
                    self.robot,
                    j,
                    p.POSITION_CONTROL,
                    targetPosition=float(a),
                    force=200,
                )
            if self.cfg.record_gif:
                from .recording import Replay

                if not self.images:
                    raise ValueError("Recording requires an image directory")
                self.replay = Replay(
                    self.images,
                    c,
                    (*scene.DEST_XY, scene.SUCCESS_TOLERANCE),
                    scene.TABLE_Z,
                )
                self.replay.capture("start", 650)
            return self
        except BaseException:
            if p.isConnected():
                p.disconnect()
            raise

    def __exit__(self, *exc):
        try:
            if self.images and p.isConnected():
                self.capture("final")
                if self.replay:
                    self.replay.finish("stopped" if exc[0] else self.stage)
        finally:
            if p.isConnected():
                p.disconnect()

    def capture(self, name):
        if self.images:
            rgb = vision.render(np.random.default_rng(self.case.camera))[0]
            Image.fromarray(rgb).save(self.images / (name + ".png"))

    def observe(self, tag):
        self.stage = tag
        for retry in range(self.cfg.max_obs_retries + 1):
            cid = self.case.camera if not retry else self.case.camera + 7919 * retry
            self.view_index += 1
            path = (
                self.images / f"{self.view_index:02}_{tag}.png" if self.images else None
            )
            try:
                xy, others, conf, iou, n, missing = vision.observe(
                    self.model,
                    self.case.name,
                    self.body,
                    cid,
                    self.other_names,
                    path,
                    rgb_sigma=self.cfg.rgb_sigma,
                    depth_sigma_mm=self.cfg.depth_sigma_mm,
                )
                if (
                    missing
                    or not np.isfinite([*xy, conf, iou]).all()
                    or any(not np.isfinite(o["xy"]).all() for o in others)
                ):
                    raise RuntimeError(
                        f"Missing distractors or invalid coordinates {missing}"
                    )
            except RuntimeError as exc:
                self.event("observation_rejected", camera=cid, error=str(exc))
                if retry == self.cfg.max_obs_retries:
                    raise Abort(f"Detection failed: {exc}") from exc
                self.log["camera_retries"] += 1
                continue
            gap = candidates.grasp_clearance(self.case.name, xy, others)
            # The segmentation score never enters State or action ranking.
            self.log["target_correct"] &= bool(iou >= MIN_IOU)
            self.log["observations"] += 1
            self.event(
                "observation",
                camera=cid,
                confidence=float(conf),
                score_iou=float(iou),
                xy=xy.tolist(),
                gap_m=gap if np.isfinite(gap) else None,
                detections=n,
            )
            return View(xy, others, float(conf), gap)

    def activate(self):
        p.changeDynamics(self.body, -1, mass=self.case.mass)

    def forbidden(self, source, other, contact):
        self.event(
            "contact_abort",
            source=source,
            other=other,
            link=contact[3],
            distance_m=contact[8],
        )
        raise Abort(f"Forbidden contact: {source} / {other}")

    def monitor(self):
        target = p.getContactPoints(self.robot, self.body)
        if self.stage == "push":
            self.log["push_contact"] |= bool(target)
        for c in target:
            if c[3] not in ((8, 9, 10) if self.stage == "push" else FINGERS):
                self.log["arm_contact"] = True
                self.forbidden("arm", "target", c)
        for o in self.obstacles:
            for src, label in ((self.robot, "robot"), (self.body, "target")):
                hits = p.getContactPoints(src, o)
                if hits:
                    self.log["obstacle_contact"] = True
                    self.forbidden(label, o, hits[0])
        for c in p.getContactPoints(self.robot, self.table):
            if c[3] >= 3:
                self.log["table_contact"] = True
                self.forbidden("robot", "table", c)
        if self.stage in ("carry", "place") and p.getContactPoints(
            self.body, self.table
        ):
            self.log["payload_contact"] = True
            self.forbidden(
                "payload", "table", p.getContactPoints(self.body, self.table)[0]
            )

    def steps(self, n):
        for i in range(n):
            p.stepSimulation()
            self.monitor()
            if self.replay:
                self.replay.tick(self.stage)
            if self.check_hold and i % 10 == 9:
                self.check_hold()

    def fingers(self, opening, duration=240):
        for j in FINGERS:
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL, targetPosition=opening, force=20
            )
        self.steps(duration)

    def joint_target(self, q, duration, force=120):
        for j, a in enumerate(q):
            p.setJointMotorControl2(
                self.robot, j, p.POSITION_CONTROL, targetPosition=float(a), force=force
            )
        self.steps(duration)

    def move(self, q, settle=300):
        start = scene.joint_positions(self.robot)
        n = max(1, int(np.ceil(np.max(np.abs(q - start)) / 0.045)))
        for k in range(1, n + 1):
            self.joint_target(start + (q - start) * (k / n), 80)
        self.joint_target(q, settle)
        if np.max(np.abs(scene.joint_positions(self.robot) - q)) > 0.12:
            raise Abort("Joint tracking error")

    def push(self, view, rng):
        c = self.case
        if (
            c.name != "box"
            or c.layout not in ("blocked", "clear")
            or self.log["push_started"]
        ):
            raise Abort("Push forbidden by scene or episode budget")
        self.stage = "push_plan"
        self.fingers(0.0)
        diag = {}
        plan = candidates.plan_push(
            self.robot,
            self.table,
            self.body,
            self.obstacles,
            view.xy,
            view.others,
            rng,
            diag,
        )
        self.event("push_search", diagnostics=diag)
        if plan is None:
            raise Abort("No screened push")
        self.stage = "push_approach"
        for q in plan["approach"]:
            self.move(q)
        self.activate()
        self.steps(240)
        initial = np.array(p.getBasePositionAndOrientation(self.body)[0])
        self.stage = "push"
        self.log["push_started"] = True
        for q in plan["stroke"]:
            self.joint_target(q, 120, 40)
            if np.max(np.abs(scene.joint_positions(self.robot) - q)) > 0.12:
                raise Abort("Push tracking error")
        self.stage = "push_retreat"
        dest = np.asarray(scene.tcp(self.robot)[0]) + [0, 0, 0.12]
        q = kinematics.solve_waypoint(
            self.robot,
            dest,
            plan["orientation"],
            scene.joint_positions(self.robot),
            self.table,
            self.obstacles,
            rng=rng,
        )
        if q is None:
            raise Abort("Cannot retreat after push")
        self.move(q)
        self.fingers(0.04)
        home = np.asarray(scene.HOME_Q)
        if not kinematics.checked_joint_edge(
            self.robot,
            self.table,
            self.obstacles,
            scene.joint_positions(self.robot),
            home,
            self.body,
        ):
            raise Abort("Return to camera blocked")
        self.move(home)
        self.steps(240)
        final = np.asarray(p.getBasePositionAndOrientation(self.body)[0])
        distance = float(np.dot((final - initial)[:2], plan["direction"]))
        error = float(np.linalg.norm(final[:2] - plan["goal"]))
        self.event(
            "push_result",
            distance_m=distance,
            error_m=error,
            direction_deg=plan["angle"],
        )
        if not (
            self.log["push_contact"]
            and distance >= 0.04
            and error < 0.04
            and p.getContactPoints(self.body, self.table)
            and not p.getContactPoints(self.robot, self.body)
        ):
            raise Abort("Physical push failed")
        self.log["push_physical"] = True
        after = self.observe("redetect")
        shift = float(np.dot(after.xy - view.xy, plan["direction"]))
        self.event("push_visual", shift_m=shift)
        if shift < MIN_VISUAL_PUSH:
            raise Abort("Camera could not verify the push")
        self.log["push_verified"] = True
        return after
