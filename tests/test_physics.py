"""Opt in with V4_PHYSICS=1. These tests create headless PyBullet clients."""

import os

import numpy as np
import pytest

if os.environ.get("V4_PHYSICS") != "1":
    pytest.skip(
        "Set V4_PHYSICS=1 for headless simulation tests", allow_module_level=True
    )

from tabletop import kinematics, scene
from tabletop.config import ROOT, Recoverable, Settings, cases
from tabletop.episode import initial, run
from tabletop.grip import Hold, forces, set_opening
from tabletop.planning import Planner, quality
from tabletop.policy import Policy
from tabletop.world import World, p, relative_pose, snapshot


@pytest.fixture(scope="module")
def model():
    import torch
    from ultralytics import YOLO

    torch.set_num_threads(1)
    return YOLO(str(ROOT / "models/best.pt"))


def one(name, layout):
    return next(cases([1076], 1, [name], [layout]))


def test_bilateral_force_and_scoring():
    def point(j, f):
        return (0, 0, 0, j, 0, 0, 0, 0, 0, f)

    assert forces([point(9, 4), point(9, 2), point(10, 3)]) == ([6.0, 3.0], 0.5)
    assert forces([]) == ([0, 0], 0)
    good = quality(0.9, 0.6, 0.7, 2, 0.9)[0]
    assert good > quality(0.9, 0.1, 0.7, 2, 0.9)[0]
    assert good > quality(0.9, 0.6, 0.7, 6, 0.9)[0]


def test_scene_order_unchanged():
    from mie1075_extended_trials import scenes

    old = list(scenes(1077, 10))
    for case in cases([1077], 10, layouts=["multi"]):
        assert (case.name, case.trial, case.x, case.y, case.yaw, case.camera) in old


def test_preview_restores_world_and_scores_multiple_grasps():
    case = one("cup", "single")
    with World(case, Settings(pool=2), None, initial(case, Policy())) as w:
        w.fingers(0.04)
        orig = p.getBasePositionAndOrientation(w.body)
        q = scene.joint_positions(w.robot)
        planner = Planner(w, "top")
        plan = planner.choose(np.array([case.x, case.y]), set())
        assert plan is not None
        ranked = w.log["events"][-1]["candidates"]
        assert len(ranked) == 2 and plan.score == max(c["score"] for c in ranked)
        assert [s.stage for s in plan.predicted] == [
            "lift",
            "carry",
            "place",
            "retreat",
        ]
        np.testing.assert_allclose(q, scene.joint_positions(w.robot), atol=1e-10)
        assert p.getBasePositionAndOrientation(w.body) == orig
        with pytest.raises(RuntimeError):
            with snapshot():
                kinematics.reset_arm(w.robot, np.zeros(7))
                raise RuntimeError("deliberate test exception")
        np.testing.assert_allclose(q, scene.joint_positions(w.robot), atol=1e-10)
    assert not p.isConnected()


def test_held_cup_blocks_bare_arm_edge_and_rrt_star_detours():
    # Purpose-built kinematic fixture. The extra obstacle is inserted only after
    # obtaining two carry endpoints. This is not a pick-and-place success record.
    case = one("cup", "single")
    cfg = Settings(pool=1, rrt_iterations=160)
    with World(case, cfg, None, initial(case, Policy())) as w:
        w.fingers(0.04)
        planner = Planner(w, "top")
        plan = planner.choose(np.array([case.x, case.y]), set())
        seg = next(s for s in plan.predicted if s.stage == "carry")
        a, b = seg.path[0], seg.path[-1]
        with snapshot():
            kinematics.reset_arm(w.robot, plan.approach[-1].path[-1])
            rel = relative_pose(w.robot, w.body)
            kinematics.reset_arm(w.robot, 0.5 * (a + b))
            pos = p.multiplyTransforms(*scene.tcp(w.robot), *rel)[0]
        shape = p.createCollisionShape(p.GEOM_SPHERE, radius=0.014)
        obs = p.createMultiBody(
            baseMass=0, baseCollisionShapeIndex=shape, basePosition=pos
        )
        w.obstacles.append(obs)
        with snapshot():
            set_opening(w.robot, 0.032)
            for t in np.linspace(0, 1, 40):
                kinematics.reset_arm(w.robot, a + t * (b - a))
                assert not p.getClosestPoints(w.robot, obs, 0.001)
            assert not planner.edge(a, b, rel, "fingers")
            assert planner.valid(a, rel, "fingers") and planner.valid(b, rel, "fingers")
            kinematics.reset_arm(w.robot, a)
            planner.detours = 0
            planner.rng = planner.random_stream(22)
            bypass = planner.segment(
                "carry", a, seg.target, seg.orientation, rel, "fingers"
            )
            assert len(bypass.path) > 2
            assert all(
                planner.edge(x, y, rel, "fingers")
                for x, y in zip(bypass.path, bypass.path[1:], strict=False)
            )
            assert planner.stats["rrt_connected"] >= 1


def test_push_control_and_reobservation(model):
    control = run(one("box", "control"), Settings(), model, Policy("ml"))
    assert control["push_recommended"] and not control["push_started"]
    assert not control["success"] and control["attempts"] == 0
    result = run(one("box", "blocked"), Settings(), model, Policy("ml"))
    assert result["push_verified"] and result["observations"] == 2
    assert result["decision_trace"].count("push") == 1
    assert result["transitions"][0]["next_state"] is not None
    assert result["success"]


@pytest.mark.parametrize("obj", ["cup", "bottle"])
def test_first_closure_fault_changes_plan_without_respawn(model, monkeypatch, obj):
    real = Hold.measure

    def failed_first_close(self, strict=False):
        real(self, strict)
        if self.w.log["attempts"] == 1 and self.w.stage == "close" and strict:
            raise Recoverable("Synthetic sensor rejection in test only")

    monkeypatch.setattr(Hold, "measure", failed_first_close)
    scenes = []
    create = scene.build

    def track_scene(*args, **kwargs):
        scenes.append(1)
        return create(*args, **kwargs)

    monkeypatch.setattr(scene, "build", track_scene)
    r = run(one(obj, "single"), Settings(), model, Policy("ml"))
    tried = [e["candidate"] for e in r["events"] if e["event"] == "attempt"]
    assert len(scenes) == 1 and len(set(tried)) == 2
    assert r["observations"] == 2 and r["retries"] == 1
    assert not r["first_attempt_success"] and r["recovered_success"]


def test_online_rl_and_per_step_contact_telemetry(model):
    agent = Policy("rl", training=True)
    r = run(one("bottle", "single"), Settings(), model, agent)
    assert r["success"]
    assert sum(sum(x.values()) for x in agent.table.visits.values()) == len(
        r["transitions"]
    )
    measurements = {e["stage"] for e in r["events"] if e["event"] == "grip_check"}
    assert {"close", "test_lift", "lift", "carry", "place"} <= measurements
    assert not r["obstacle_contact"] and not r["table_contact"]


def test_refined_candidates_have_distinct_wrist_poses_and_shorter_entry():
    from tabletop.planning import bottle_alternatives

    poses = list(bottle_alternatives(np.array([0.50, 0.06])))
    assert len(poses) == 24
    assert len({(c["azimuth"], c["roll"], c["height_offset_m"]) for c in poses}) == 24
    for c in poses:
        _, pre, grasp = c["poses"]
        np.testing.assert_allclose(grasp - pre, 0.046 * c["direction"])


def test_buffer_rejects_forearm_near_table_in_development_case(model):
    case = next(cases([4101], 1, ["box"], ["single"], randomized=True))
    r = run(case, Settings(), model, Policy("rl"))
    assert r["success"] and not r["table_contact"]
    assert not any(e.get("candidate") == "side-18" for e in r["events"])


def test_rrt_star_motor_transfer(model, tmp_path):
    from tabletop.detour import exercise

    result = exercise(model, tmp_path / "detour")
    assert result["success"] and result["rrt_executed"]
    assert len(result["carry_waypoints"]) > 1
    assert all(len(w["measured"]) == 7 for w in result["carry_waypoints"])
    assert not result["obstacle_contact"]


def test_bottle_replay(model, tmp_path):
    from PIL import Image

    frames = tmp_path / "frames"
    result = run(
        one("bottle", "multi"), Settings(record_gif=True), model, Policy("ml"), frames
    )
    assert result["success"] and result["error_xy_m"] < 0.002
    with Image.open(frames / "replay.gif") as gif:
        assert gif.n_frames > 5
        gif.seek(gif.n_frames - 1)
        gif.load()


def test_hand_clearance_avoids_box_contact(model):
    case = next(cases([5104], 1, ["box"], ["single"], randomized=True))
    result = run(case, Settings(hand_clearance_m=0.003), model, Policy("rl"))
    assert result["success"] and not result["obstacle_contact"]


def test_moving_obstacle_stops_before_contact(model, tmp_path):
    from tabletop.detour import exercise

    row = exercise(model, tmp_path / "moving", moving=True)
    assert not row["success"]
    assert not row["obstacle_contact"]
    assert any(e["event"] == "proximity_stop" for e in row["events"])


@pytest.mark.parametrize("layout", ["single", "multi"])
def test_tilted_box_release(model, layout):
    case = next(cases([6108], 1, ["box"], [layout], randomized=True))
    result = run(
        case,
        Settings(hand_clearance_m=0.003, compensate_tilt=True),
        model,
        Policy("ml"),
    )
    assert any(e["event"] == "release_prediction" for e in result["events"])
    assert result["success"] and 0.003 <= result["release_clearance_m"] <= 0.035
    assert not result["payload_contact"]
