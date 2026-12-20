"""Fast checks. No GPU, model inference or PyBullet client required."""

import json
from copy import deepcopy
from dataclasses import replace

import numpy as np
import pytest

from tabletop.config import GUARD, MODELS, Settings, cases
from tabletop.learn import train
from tabletop.policy import Policy, QTable, State, allowed_actions
from tabletop.records import combine, verify, write_json
from tabletop.rrtstar import length, search


def test_same_pose_across_policies_and_controls():
    all_rows = list(cases([1077, 1078], 3, randomized=True))
    assert len(all_rows) == 54
    boxes = list(cases([1077], 3, ["box"], ["blocked", "control"], True))
    assert boxes == [
        r for r in all_rows if r.seed == 1077 and r.layout in ("blocked", "control")
    ]
    for a, b in zip(boxes[::2], boxes[1::2], strict=False):
        assert a == replace(b, layout="blocked")
    assert len({r.camera for r in cases([1], 12, ["bottle"], ["single"])}) == 12


@pytest.mark.parametrize(
    "seeds,trials,objects,layouts",
    [
        ([1, 1], 1, ["bottle"], ["single"]),
        ([-1], 1, ["box"], ["clear"]),
        ([2], 1, ["cup"], ["blocked"]),
        ([1], 0, ["cup"], ["single"]),
        ([1], 1, ["box"], ["multi", "multi"]),
    ],
)
def test_reject_bad_runs(seeds, trials, objects, layouts):
    with pytest.raises(ValueError):
        list(cases(seeds, trials, objects, layouts))


def test_bounded_retry_config():
    for options in (
        dict(pool=0),
        dict(retries=3),
        dict(step_rad=0),
        dict(side_budget=181),
    ):
        with pytest.raises(ValueError):
            Settings(**options)


def test_mask_before_and_after_push():
    box = next(cases([1], 1, ["box"], ["blocked"]))
    obs = State("box", 1, 0.85, 0.010)
    assert allowed_actions(box, obs, set(), True) == ("push",)
    assert allowed_actions(box, replace(obs, gap=GUARD), set(), True) == ("top", "side")
    assert not allowed_actions(replace(box, layout="control"), obs, set(), True)
    assert not allowed_actions(box, replace(obs, pushed=True), set(), True)
    assert not allowed_actions(box, obs, set(), False)
    assert allowed_actions(box, replace(obs, pushed=True, gap=0.04), {"top"}, True) == (
        "side",
    )


def test_table_updates_are_masked_and_discounted():
    q = QTable(alpha=0.5, gamma=0.9)
    q.update("after", "side", 1)
    q.update("after", "top", 10)
    # A masked action with a larger Q-value must never influence the backup.
    value = q.update("before", "push", -0.08, "after", ["side"])
    assert value == pytest.approx(0.5 * (-0.08 + 0.9 * 0.5))
    assert QTable(q.export()).values("before", ["push"]) == {"push": value}
    assert q.update("before", "push", -1) == pytest.approx(0.5 * (value - 1))


def test_eval_is_frozen_and_exploration_visits_untried_actions():
    s = State("bottle", 0, 0.8, float("inf"))
    train_policy = Policy("rl", training=True)
    train_policy.table.update(s.key(("side", "top")), "top", 1.0)
    assert train_policy.choose(s, ("side", "top"))[0] == "side"
    evaluation = Policy("rl")
    before = deepcopy(evaluation.table.export())
    for _ in range(4):
        assert evaluation.choose(s, ("side",))[0] == "side"
    assert before == evaluation.table.export()


def test_forest_fit_export_and_held_out_group():
    from tabletop.config import ROOT

    model = json.loads((MODELS / "forest.json").read_text())
    assert set(model["training_seeds"]).isdisjoint({model["validation_seed"]})
    assert model["training_rows"] == 72 and model["validation_rows"] == 36
    rf = Policy("ml")
    assert rf.choose(State("bottle", 2, 0.9, 0.12), ("top", "side"))[0] == "side"
    assert rf.choose(State("cup", 0, 0.9, float("inf")), ("top", "side"))[0] == "top"
    root = ROOT / "data"
    if root.exists():
        refit = train(root, 1079)
        assert refit["training_rows"] == 72
        assert refit["validation_rows"] == 36


def test_star_around_obstacle_rewires_and_improves():
    def clear(a, b):
        d = b - a
        t = np.clip(np.dot([0.5, 0.5] - a, d) / max(np.dot(d, d), 1e-8), 0, 1)
        return np.linalg.norm(a + t * d - [0.5, 0.5]) > 0.20

    result = search(
        [0.05, 0.5],
        [0.95, 0.5],
        [0, 0],
        [1, 1],
        clear,
        np.random.default_rng(42),
        250,
        0.085,
    )
    assert len(result.path) > 2 and result.rewires > 0
    assert all(clear(a, b) for a, b in zip(result.path, result.path[1:], strict=False))
    assert result.final_cost < result.first_cost
    assert result.final_cost == pytest.approx(length(result.path))


def test_no_invalid_or_unchecked_shortcut():
    rng = np.random.default_rng(37)
    a, b = [0.1], [0.9]

    def wall(a, b):
        return (a[0] - 0.5) * (b[0] - 0.5) > 0

    assert search(a, b, [0], [1], wall, rng, 100, 0.05).path == []
    assert search([-0.1], b, [0], [1], lambda *_: True, rng).path == []
    assert len(search(a, b, [0], [1], lambda *_: True, rng).path) == 2
    with pytest.raises(ValueError):
        search(a, b, [0], [1], wall, rng, 20, 0)


def demo_record():
    case = next(cases([8], 1, ["box"], ["single"])).row()
    meta = dict(cases=[case], policies=["geometry"])
    row = dict(
        **case,
        policy="geometry",
        status="complete",
        success=True,
        push_started=False,
        push_verified=False,
        push_physical=False,
        push_contact=False,
        obstacle_contact=False,
        table_contact=False,
        payload_contact=False,
        arm_contact=False,
        on_table=True,
        released=True,
        lifted=True,
        transported=True,
        placement_success=True,
        observations=1,
        attempts=1,
        target_correct=True,
        error="",
        error_xy_m=0.019,
        recovered_success=False,
        first_attempt_success=True,
        stage="complete",
        retries=0,
        candidates=4,
        seconds=1.0,
        rrt_calls=0,
        rrt_connected=0,
        rrt_executed=False,
        decision_trace=["top"],
    )
    return meta, row


def test_reject_missing_duplicate_mismatched_or_inconsistent_success():
    meta, row = demo_record()
    verify([row], meta)
    with pytest.raises(ValueError):
        verify([], meta)
    with pytest.raises(ValueError):
        verify([row, row], meta)
    for change in (
        dict(camera=4),
        dict(error_xy_m=0.04),
        dict(released=False),
        dict(target_correct=False),
        dict(arm_contact=True),
        dict(success="False"),
        dict(push_verified=True),
        dict(obstacle_contact=True),
        dict(first_attempt_success=False),
    ):
        with pytest.raises(ValueError):
            verify([{**row, **change}], meta)


def test_combination_requires_identical_physics(tmp_path):
    meta, row = demo_record()
    meta.update(
        version="4",
        training=False,
        weights_sha256="w",
        model_sha256={},
        settings={},
        dependencies={},
        python="3",
        packages={},
    )
    dirs = []
    for policy in ("geometry", "rl"):
        d = tmp_path / policy
        d.mkdir()
        dirs.append(d)
        write_json(
            d / "manifest.json",
            dict(meta, policies=[policy], training_seed_overlap={policy: []}),
        )
        (d / "episodes.jsonl").write_text(json.dumps(dict(row, policy=policy)) + "\n")
    assert len(combine(dirs, tmp_path / "valid")) == 4
    with pytest.raises(ValueError):
        combine(dirs + dirs, tmp_path / "duplicate")
    path = dirs[0] / "manifest.json"
    edited = json.loads(path.read_text())
    edited["settings"]["retries"] = 2
    path.write_text(json.dumps(edited))
    with pytest.raises(ValueError):
        combine(dirs, tmp_path / "invalid")
