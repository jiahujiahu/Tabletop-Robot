"""Execute a screened plan with feedback. No resets or attachments during execution."""

import numpy as np

from . import kinematics, scene
from .config import Abort, Recoverable
from .grip import Hold
from .planning import Reject
from .world import p, snapshot


def follow(w, planner, segment, holding=False):
    w.stage = segment.stage
    # Revalidate edges at the measured starting joint state and tool offset.
    from .world import relative_pose

    for q in segment.path[1:]:
        relative = relative_pose(w.robot, w.body) if holding else None
        contact = "none" if w.stage in ("approach", "align") else "fingers"
        if w.stage == "test_lift" or (
            w.stage == "lift" and not w.cfg.test_lift(w.case.name)
        ):
            contact = "liftoff"
        with snapshot():
            ok = planner.edge(scene.joint_positions(w.robot), q, relative, contact)
        if not ok:
            raise Abort(f"Live {w.stage} edge failed screening")
        w.move(q)
    xyz, rot = scene.tcp(w.robot)
    gap = float(np.linalg.norm(np.asarray(xyz) - segment.target))
    w.event("waypoint", error_m=gap, edges=len(segment.path) - 1)
    if gap > kinematics.POS_TOL or (
        segment.orientation is not None
        and kinematics.orientation_error(rot, segment.orientation) > kinematics.ROT_TOL
    ):
        raise Abort("Executed pose outside tolerance")


def execute(w, planner, plan):
    c = plan.candidate
    w.log["attempts"] += 1
    w.event("attempt", number=w.log["attempts"], candidate=plan.uid, score=plan.score)
    for seg in plan.approach:
        follow(w, planner, seg)
    w.stage = "close"
    w.activate()
    w.fingers(0.0)
    hold = Hold(w)
    hold.measure(strict=True)
    w.capture(f"grip_{w.log['attempts']}")
    w.check_hold = hold.measure
    try:
        try:
            path = planner.measured_tail(c, "test_lift")
        except Reject as exc:
            raise Recoverable(f"Measured grip changed the path: {exc}") from exc
        for seg in path:
            if seg.stage not in ("test_lift", "lift"):
                break
            follow(w, planner, seg, holding=True)
            hold.measure(strict=True)
            bottom = p.getAABB(w.body)[0][2] - scene.TABLE_Z
            if seg.stage == "test_lift" and bottom < 0.005:
                raise Recoverable("Bottle did not clear the table in the test lift")
            if seg.stage == "lift" and bottom < 0.025:
                raise Abort("Inadequate lift")
        w.log["lifted"] = True
        w.capture(f"lifted_{w.log['attempts']}")
        for begin in ("carry", "place"):
            w.stage = begin
            try:
                seg = planner.measured_tail(c, begin)[0]
            except Reject as exc:
                raise Abort(f"Revalidation failed: {exc}") from exc
            follow(w, planner, seg, holding=True)
            hold.measure(strict=True)
            if begin == "carry":
                w.log["transported"] = True
                w.log["rrt_executed"] = len(seg.path) > 2
    finally:
        w.check_hold = None
    w.stage = "release"
    clearance = float(p.getAABB(w.body)[0][2] - scene.TABLE_Z)
    w.log["release_clearance_m"] = clearance
    if not 0.003 <= clearance <= 0.035:
        raise Abort("Release height outside 3–35 mm")
    hold.measure(strict=True)
    w.fingers(0.04, 600)
    w.stage = "retreat"
    try:
        with snapshot():
            seg = planner.retreat(c, scene.joint_positions(w.robot))
    except Reject as exc:
        raise Abort(f"Cannot withdraw: {exc}") from exc
    follow(w, planner, seg)
    w.steps(240)
    w.stage = "verify"
    final = np.asarray(p.getBasePositionAndOrientation(w.body)[0])
    err = float(np.linalg.norm(final[:2] - scene.DEST_XY))
    on_table = bool(p.getContactPoints(w.body, w.table))
    released = not bool(p.getContactPoints(w.robot, w.body))
    w.log.update(
        error_xy_m=err,
        on_table=on_table,
        released=released,
        placement_success=bool(err < scene.SUCCESS_TOLERANCE and on_table and released),
    )
    if not w.log["placement_success"]:
        raise Abort("Final placement check failed")
    if not w.log["target_correct"]:
        raise Abort("Target IoU below threshold")
    w.stage = "complete"


def recover(w, planner, plan):
    """Only before full lift. Lower if necessary, release near the table, reverse,
    reacquire and plan another candidate in this very same scene.
    """
    if w.stage not in ("close", "test_lift") or w.log["retries"] >= w.cfg.retries:
        raise Abort("No eligible local recovery")
    if any(
        w.log[k]
        for k in ("obstacle_contact", "table_contact", "arm_contact", "payload_contact")
    ):
        raise Abort("Recovery forbidden after contact")
    w.check_hold = None
    w.log["retries"] += 1
    w.stage = "recover"
    bottom = p.getAABB(w.body)[0][2] - scene.TABLE_Z
    if bottom > 0.030:
        raise Abort("Recovery height too large")
    if bottom > 0.006:
        from .world import relative_pose

        q = plan.approach[-1].path[-1]
        with snapshot():
            if not planner.edge(
                scene.joint_positions(w.robot),
                q,
                relative_pose(w.robot, w.body),
                "liftoff",
            ):
                raise Abort("Recovery descent blocked")
        w.move(q)
    if p.getAABB(w.body)[0][2] - scene.TABLE_Z > 0.008:
        raise Abort("Cannot release near table")
    w.fingers(0.04, 360)
    if not p.getContactPoints(w.body, w.table):
        raise Abort("Target is not supported after release")
    for idx, seg in enumerate(reversed(plan.approach)):
        q = seg.path[0]
        with snapshot():
            if not planner.edge(
                scene.joint_positions(w.robot),
                q,
                None,
                "fingers" if idx == 0 else "none",
            ):
                raise Abort("Return path blocked")
        w.move(q)
    w.steps(100)
    if p.getMatrixFromQuaternion(p.getBasePositionAndOrientation(w.body)[1])[8] < 0.96:
        raise Abort("Target tilted after release")
    w.event("returned_for_retry", excluded=plan.uid)
    return w.observe("reacquire")
