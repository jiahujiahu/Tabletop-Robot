"""Kinematic screening, carried-shape sweeps and candidate ranking."""

from collections import Counter
from dataclasses import dataclass
from time import perf_counter

import numpy as np

from . import candidates, kinematics, scene
from .config import CLEARANCE, FINGERS, LIFT, RELEASE
from .grip import preview
from .rrtstar import length, search
from .world import p, relative_pose, snapshot


@dataclass
class Segment:
    stage: str
    target: np.ndarray
    orientation: tuple | None
    path: list


@dataclass
class Plan:
    uid: str
    candidate: dict
    approach: list
    score: float
    components: dict
    grip: dict
    predicted: list


class Reject(Exception):
    """This candidate cannot be executed under the current screening rules."""


def bottle_alternatives(xy):
    """Fill gaps in the 45-degree azimuth grid with shorter side approaches."""
    phi = np.arctan2(xy[1], xy[0])
    center = np.array([*xy, scene.TABLE_Z + scene.SPECS["bottle"][2] / 2 + 0.004])
    for dz in (0.0, 0.014):
        for delta in (1, -1, 3, -3, 5, -5):
            angle = float(phi + delta * np.pi / 8)
            direction = np.array([np.cos(angle), np.sin(angle), 0.0])
            grasp = center + [0.0, 0.0, dz]
            pre = grasp - 0.046 * direction
            for roll in (0.0, np.pi):
                ori = p.getQuaternionFromEuler((0, np.pi / 2, angle))
                ori = p.multiplyTransforms(
                    [0, 0, 0], ori, [0, 0, 0], p.getQuaternionFromEuler((0, 0, roll))
                )[1]
                yield dict(
                    azimuth=angle,
                    roll=roll,
                    direction=direction,
                    orientation=ori,
                    orientations=[ori] * 3,
                    axial_offset_m=0.0,
                    height_offset_m=dz,
                    poses=[pre - 0.014 * direction + [0, 0, 0.080], pre, grasp],
                )


def quality(stability, clearance, placement, travel, alignment):
    parts = dict(
        stability=stability,
        clearance=clearance,
        placement=placement,
        economy=float(np.exp(-travel / 5)),
        alignment=alignment,
    )
    weights = dict(
        stability=0.30, clearance=0.25, placement=0.20, economy=0.15, alignment=0.10
    )
    if not all(0 <= x <= 1 for x in parts.values()):
        raise ValueError("Invalid grasp metric")
    return sum(weights[k] * parts[k] for k in weights), parts


class Planner:
    def __init__(self, w, mode):
        self.w = w
        self.mode = mode
        self.idx = 0
        self.detours = 0
        self.rng = None
        self.shortest = 0.06
        self.stats = Counter()

    def random_stream(self, phase):
        # No rejected mode or candidate consumes random numbers for later candidates.
        return np.random.default_rng(
            [
                self.w.case.camera,
                1 if self.mode == "side" else 0,
                self.idx,
                self.w.log["retries"],
                phase,
            ]
        )

    def valid(self, q, relative=None, contact="none", measure=False):
        """Update kinematics inside snapshot(), including the entire carried body."""
        w = self.w
        kinematics.reset_arm(w.robot, q)
        if relative is not None:
            p.resetBasePositionAndOrientation(
                w.body, *p.multiplyTransforms(*scene.tcp(w.robot), *relative)
            )
        p.performCollisionDetection()
        # A near-table arm can trip Bullet's contact monitor before penetration.
        # Keep additional tracking room for the forearm and hand. Preserve the
        # fingertip clearance needed to grasp a short object at table height.
        buffer = 0.006 if w.cfg.screening == "buffered" else CLEARANCE
        if any(
            c[3] >= 3 and (c[3] not in (9, 10) or c[8] <= CLEARANCE)
            for c in p.getClosestPoints(w.robot, w.table, buffer)
        ):
            return False
        # A near miss at the palm can become a contact under motor tracking.
        # Keep the extra margin off the fingertips during intentional contact.
        hits = p.getClosestPoints(w.robot, w.body, w.cfg.hand_clearance_m)
        if any(c[3] not in FINGERS or (contact == "none" and c[8] <= 0) for c in hits):
            return False
        if relative is not None and p.getClosestPoints(
            w.body, w.table, -0.001 if contact == "liftoff" else CLEARANCE
        ):
            return False
        for o in w.obstacles:
            sources = (w.robot, w.body) if relative is not None else (w.robot,)
            for a in sources:
                distances = p.getClosestPoints(a, o, 0.06 if measure else CLEARANCE)
                if distances:
                    gap = min(c[8] for c in distances)
                    if gap <= CLEARANCE:
                        return False
                    if measure:
                        self.shortest = min(self.shortest, float(gap))
        return True

    def edge(self, a, b, relative=None, contact="none", measure=False):
        n = max(1, int(np.ceil(np.max(np.abs(b - a)) / self.w.cfg.step_rad)))
        return all(
            self.valid(a + (b - a) * (i / n), relative, contact, measure)
            for i in range(n + 1)
        )

    def endpoint(self, prev, target, ori, relative):
        """Find a collision-free goal even when direct joint interpolation is blocked."""
        w = self.w
        lo, hi = kinematics.limits(w.robot)
        for guess in [prev, np.asarray(scene.HOME_Q)] + [
            self.rng.uniform(lo, hi) for _ in range(4)
        ]:
            kinematics.reset_arm(w.robot, guess)
            q = np.asarray(
                p.calculateInverseKinematics(
                    w.robot,
                    11,
                    list(target),
                    targetOrientation=ori,
                    maxNumIterations=1000,
                    residualThreshold=1e-6,
                )[:7]
            )
            if not np.isfinite(q).all() or np.any(q < lo) or np.any(q > hi):
                continue
            if not self.valid(q, relative, "fingers"):
                continue
            xyz, rot = scene.tcp(w.robot)
            if (
                np.linalg.norm(xyz - target) <= kinematics.POS_TOL
                and kinematics.orientation_error(rot, ori) <= kinematics.ROT_TOL
            ):
                return q
        return None

    def segment(self, stage, start, target, ori, relative=None, contact="none"):
        w = self.w
        # V2 checks FK, limits, table and bare-arm interpolation. Recheck at
        # the configured resolution and add the carried shape below.
        goal = kinematics.solve_waypoint(
            w.robot,
            target,
            ori,
            start,
            w.table,
            w.obstacles,
            w.body if relative is None else None,
            contact == "fingers",
            rng=self.rng,
            attempts=3
            if stage in ("approach", "align", "grasp") and self.mode == "side"
            else 5,
        )
        path = None
        if goal is not None and self.edge(start, goal, relative, contact, True):
            path = [start, goal]
        elif (
            stage == "carry"
            and w.cfg.planner != "direct"
            and w.cfg.rrt_iterations
            and self.detours < w.cfg.detours
        ):
            self.detours += 1
            self.stats["rrt_calls"] += 1
            if goal is None or not self.valid(goal, relative, contact):
                goal = self.endpoint(start, target, ori, relative)
            if goal is not None:
                lo, hi = kinematics.limits(w.robot)

                def clear(a, b):
                    return self.edge(a, b, relative, contact)

                result = search(
                    start,
                    goal,
                    lo,
                    hi,
                    clear,
                    self.random_stream(70 + self.detours),
                    iterations=w.cfg.rrt_iterations,
                    method=w.cfg.planner,
                )
                w.event(
                    "rrt_star" if w.cfg.planner != "rrt" else "rrt",
                    planner=w.cfg.planner,
                    nodes=result.nodes,
                    rewires=result.rewires,
                    first_cost=result.first_cost,
                    cost=result.final_cost,
                    connected=bool(result.path),
                    index=self.idx,
                )
                if result.path and all(
                    self.edge(a, b, relative, contact, True)
                    for a, b in zip(result.path, result.path[1:], strict=False)
                ):
                    self.stats["rrt_connected"] += 1
                    path = result.path
        if path is None:
            raise Reject(
                stage + ("_ik_or_arm_path" if goal is None else "_edge_or_payload")
            )
        return Segment(stage, np.asarray(target), ori, path)

    def support_height(self, relative, orientation):
        """Estimate the held object's lowest point at the planned release pose."""
        body = self.w.body
        # A tilted box reaches the table with a corner first. The nominal
        # half-height underestimates how much room that corner needs.
        tool_offset, rotation = p.multiplyTransforms([0, 0, 0], orientation, *relative)
        with snapshot():
            p.resetBasePositionAndOrientation(body, [0, 0, 0], rotation)
            half_height = -p.getAABB(body)[0][2]
        return scene.TABLE_Z + half_height, -np.asarray(tool_offset)

    def downstream(self, candidate, start, relative, offset, begin="test_lift"):
        """Build and check the remaining chain for the predicted or measured grip."""
        w = self.w
        ori = candidate["orientation"]
        grasp = np.asarray(candidate["poses"][-1])
        cz = scene.TABLE_Z + scene.SPECS[w.case.name][2] / 2
        if (
            w.cfg.compensate_tilt
            and w.case.name == "box"
            and begin in ("carry", "place")
        ):
            cz, offset = self.support_height(relative, ori)
            w.event("release_prediction", support_z_m=cz, offset_m=offset.tolist())
        lift = grasp + [0, 0, LIFT]
        goal = np.array([*scene.DEST_XY, lift[2]]) + [*offset[:2], 0.0]
        place = np.array([*scene.DEST_XY, cz + RELEASE]) + offset
        stages = [
            ("test_lift", grasp + [0, 0, 0.020]),
            ("lift", lift),
            ("carry", goal),
            ("place", place),
        ]
        items = []
        q = start
        for label, target in stages[[x[0] for x in stages].index(begin) :]:
            if label == "test_lift" and not w.cfg.test_lift(w.case.name):
                continue
            support = label == "test_lift" or (
                label == "lift" and not w.cfg.test_lift(w.case.name)
            )
            s = self.segment(
                label, q, target, ori, relative, "liftoff" if support else "fingers"
            )
            items.append(s)
            q = s.path[-1]
        # Predict opening and withdrawal with the object supported on the table.
        pos, rot = p.getBasePositionAndOrientation(w.body)
        if (
            np.linalg.norm(np.asarray(pos[:2]) - scene.DEST_XY)
            >= scene.SUCCESS_TOLERANCE
        ):
            raise Reject("predicted_miss")
        if not 0.001 <= p.getAABB(w.body)[0][2] - scene.TABLE_Z <= 0.035:
            raise Reject("predicted_release_height")
        widths = np.array([p.getJointState(w.robot, j)[0] for j in (9, 10)])
        for opening in np.linspace(widths, np.array([0.04, 0.04]), 6):
            for j, a in zip((9, 10), opening, strict=False):
                p.resetJointState(w.robot, j, float(a))
            if not self.valid(q, None, "fingers"):
                raise Reject("release_sweep")
        p.resetBasePositionAndOrientation(w.body, [*pos[:2], cz], rot)
        retreat = self.retreat(candidate, q)
        items.append(retreat)
        return items

    def retreat(self, candidate, start):
        w = self.w
        pos = np.asarray(scene.tcp(w.robot)[0])
        direction = candidate["direction"]
        target = pos - 0.09 * direction
        if abs(direction[2]) < 0.1:
            target[2] += 0.04
        seg = self.segment(
            "retreat", start, target, candidate["orientation"], contact="fingers"
        )
        if p.getClosestPoints(w.robot, w.body, 0.001):
            raise Reject("no_release_separation")
        return seg

    def candidate(self, c, uid):
        w = self.w
        self.shortest = 0.06
        self.rng = self.random_stream(11)
        q = scene.joint_positions(w.robot)
        approach = []
        for label, pos, ori in zip(
            ("approach", "align", "grasp"), c["poses"], c["orientations"], strict=False
        ):
            seg = self.segment(
                label, q, pos, ori, contact="fingers" if label == "grasp" else "none"
            )
            approach.append(seg)
            q = seg.path[-1]
        grip = preview(w)
        if grip is None:
            raise Reject("opposing_contact")
        relative = relative_pose(w.robot, w.body)
        offset = (
            np.array(scene.tcp(w.robot)[0]) - p.getBasePositionAndOrientation(w.body)[0]
        )
        tail = self.downstream(c, q, relative, offset)
        cost = sum(length(s.path) for s in approach + tail)
        lo, hi = kinematics.limits(w.robot)
        margin = min(
            float(np.min(np.minimum(s.path[-1] - lo, hi - s.path[-1]) / (hi - lo)))
            for s in tail
        )
        alignment = float(np.exp(-abs(c["height_offset_m"]) / 0.05))
        score, parts = quality(
            grip["stability"],
            min(1.0, self.shortest / 0.05),
            float(np.clip(margin / 0.12, 0, 1)),
            cost,
            alignment,
        )
        return Plan(uid, c, approach, score, parts, grip, tail)

    def choose(self, xy, exclude):
        w = self.w
        gen = (
            candidates.top_candidates
            if self.mode == "top"
            else candidates.side_candidates
        )
        budget = 25 if self.mode == "top" else w.cfg.side_budget
        start = perf_counter()
        valid = []

        def iter_poses():
            from itertools import islice

            yield from enumerate(islice(gen(xy, w.case.name), budget))
            if (
                not valid
                and self.mode == "side"
                and w.case.name == "bottle"
                and w.cfg.screening == "buffered"
            ):
                self.stats["refined_grid"] += 1
                yield from enumerate(bottle_alternatives(xy), start=180)

        for i, c in iter_poses():
            if len(valid) >= w.cfg.pool:
                break
            self.idx = i
            uid = f"{self.mode}-{i}"
            if uid in exclude:
                continue
            w.log["candidates"] += 1
            try:
                with snapshot():
                    plan = self.candidate(c, uid)
            except Reject as exc:
                self.stats[str(exc)] += 1
                continue
            valid.append(plan)
        # Keep the same pool and collision budget in the first-feasible control.
        selected = max(valid, key=lambda plan: plan.score, default=None)
        if valid and not w.cfg.rank_grasps:
            selected = valid[0]
        elapsed = perf_counter() - start
        w.log["planning_s"] += elapsed
        w.log["rrt_calls"] += self.stats["rrt_calls"]
        w.log["rrt_connected"] += self.stats["rrt_connected"]
        w.event(
            "search",
            mode=self.mode,
            stats=dict(self.stats),
            seconds=elapsed,
            candidates=[
                dict(
                    id=z.uid,
                    score=z.score,
                    terms=z.components,
                    preview=z.grip,
                    path=[s.stage for s in z.approach + z.predicted],
                )
                for z in valid
            ],
            selected=selected.uid if selected else None,
        )
        if selected:
            self.idx = int(selected.uid.split("-")[-1])
        return selected

    def measured_tail(self, c, begin):
        """Plan again from live joint angles with the measured tool-to-object offset."""
        w = self.w
        self.rng = self.random_stream(
            {"test_lift": 21, "carry": 22, "place": 23}[begin]
        )
        self.detours = 0
        self.stats = Counter()
        start = perf_counter()
        try:
            with snapshot():
                q = scene.joint_positions(w.robot)
                relative = relative_pose(w.robot, w.body)
                offset = (
                    np.asarray(scene.tcp(w.robot)[0])
                    - p.getBasePositionAndOrientation(w.body)[0]
                )
                return self.downstream(c, q, relative, offset, begin)
        finally:
            w.log["planning_s"] += perf_counter() - start
            w.log["rrt_calls"] += self.stats["rrt_calls"]
            w.log["rrt_connected"] += self.stats["rrt_connected"]
