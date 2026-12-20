"""Check saved motor runs and the model replay, with no simulation or network."""

import json

import pytest

from tabletop.config import MODELS
from tabletop.verify import EVIDENCE, check_exports, main, reproduce_q


def test_model_hashes_and_recorded_results():
    main()


def test_frozen_evaluation_and_controls():
    rows = [
        json.loads(line)
        for line in (EVIDENCE / "benchmark" / "episodes.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 162
    assert all(r["epsilon"] == 0 for r in rows)
    assert not any("updated_q" in t for r in rows for t in r["transitions"])
    controls = [r for r in rows if r["layout"] == "control"]
    assert len(controls) == 18
    assert all(
        r["stage"] == "guard" and not r["attempts"] and not r["push_started"]
        for r in controls
    )


def test_modified_model_cannot_pass_replay():
    model = json.loads((MODELS / "q.json").read_text(encoding="utf8"))
    first = next(iter(model["q"].values()))
    first[next(iter(first))] += 0.01
    with pytest.raises(ValueError, match="Q table"):
        reproduce_q(EVIDENCE / "training", model)


def test_matched_motor_fixture_records():
    detour, direct = [
        json.loads((EVIDENCE / name / "fixture.json").read_text(encoding="utf8"))
        for name in ("detour", "direct")
    ]
    for key in ("name", "camera", "x", "y", "yaw", "weights_sha256"):
        assert detour[key] == direct[key]
    for key in ("center", "radius_m"):
        assert detour["fixture"][key] == direct["fixture"][key]
    assert detour["rrt_executed"] and not direct["rrt_executed"]
    assert len(detour["carry_waypoints"]) > len(direct["carry_waypoints"]) == 1
    for trial in (direct, detour):
        assert trial["success"] and trial["released"] and trial["on_table"]
        assert not trial["obstacle_contact"] and not trial["payload_contact"]
        assert trial["error_xy_m"] < 0.04
    assert any(e["event"] == "rrt_star" and e["rewires"] > 0 for e in detour["events"])


def test_development_failures_remain_visible():
    dev = check_exports(EVIDENCE / "development")
    old = next(r for r in dev if r["policy"] == "rl" and r["layout"] == "single")
    assert old["table_contacts"] == 3
    repeat = check_exports(EVIDENCE / "recheck_boxes")[-1]
    assert repeat["table_contacts"] == 0 and repeat["successes"] == 3
    assert check_exports(EVIDENCE / "recheck_bottles")[-1]["successes"] == 0
