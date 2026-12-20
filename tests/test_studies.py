from dataclasses import replace

import numpy as np
import pytest

from studies.analysis import paired, wilson
from studies.camera import project
from studies.run import BASE
from tabletop.__main__ import controller_settings, parser
from tabletop.policy import State
from tabletop.rrtstar import search
from tabletop.vision import sensor_noise


def test_profile_and_command_line_precedence(tmp_path):
    path = tmp_path / "run.yaml"
    path.write_text("rank_grasps: false\nhand_clearance_m: 0.002\n")
    args = parser().parse_args(
        ["demo", "--config", str(path), "--hand-clearance-mm", "3"]
    )
    assert controller_settings(args) == replace(BASE, rank_grasps=False)


@pytest.mark.parametrize(
    "entry",
    [
        "retries: true",
        "rank_grasps: 1",
        "unknown: 1",
        "depth_sigma_mm: .nan",
        "planner: none",
        "retries: -1",
        "- retries",
    ],
)
def test_reject_bad_profile(tmp_path, entry):
    path = tmp_path / "bad.yaml"
    path.write_text(entry)
    with pytest.raises(ValueError):
        controller_settings(parser().parse_args(["demo", "--config", str(path)]))


def test_grouped_sign_flip():
    # Four wins, but just two independent seed blocks.
    a = {(i, j): dict(success=True) for i in (1, 2) for j in (1, 2)}
    b = {k: dict(success=False) for k in a}
    assert paired(a, b)["seed_sign_p"] == 0.5
    assert paired(a, a)["seed_sign_p"] == 1
    b.pop((1, 2))
    with pytest.raises(ValueError):
        paired(a, b)
    lo, hi = wilson(11, 12)
    assert lo == pytest.approx(0.6461, abs=0.001) and hi == pytest.approx(
        0.9851, abs=0.001
    )


def test_calibrated_projection():
    depth = np.full((12, 12), 2.0)
    k = np.array([[400, 0, 5.5], [0, 400, 5.5], [0, 0, 1]])
    pose = np.eye(4)
    pose[:3, 3] = [0.4, 0.5, 0.6]
    np.testing.assert_allclose(project(depth, [0, 0, 12, 12], k, pose), [0.4, 0.5, 2.6])
    with pytest.raises(ValueError):
        project(depth * 0, [0, 0, 12, 12], k, pose)
    with pytest.raises(ValueError):
        project(depth, [0, 0, 12, 12], k, pose * 2)


def test_sensor_noise_is_seeded_and_preserves_missing_depth():
    rgb = np.zeros((32, 32, 3), dtype=np.uint8)
    depth = np.full((32, 32), 0.95)
    depth[0] = 1
    a, b = sensor_noise(rgb, depth, 17, 12, 4)
    c, d = sensor_noise(rgb, depth, 17, 0, 4)
    np.testing.assert_array_equal(b, d)
    np.testing.assert_array_equal(b[0], depth[0])
    assert a.any() and not c.any() and (b != depth).any()


@pytest.mark.parametrize("method", ["rrt", "star", "shortcut"])
def test_planner_uses_only_checked_edges(method):
    def clear(a, b):
        samples = np.linspace(a, b, 40)
        return np.min(np.linalg.norm(samples - [0.5, 0.5], axis=1)) > 0.15

    result = search(
        [0.1, 0.5],
        [0.9, 0.5],
        [0, 0],
        [1, 1],
        clear,
        np.random.default_rng(4),
        250,
        0.09,
        method=method,
    )
    assert len(result.path) >= 3
    assert all(clear(a, b) for a, b in zip(result.path, result.path[1:], strict=False))
    if method == "rrt":
        assert result.rewires == 0


@pytest.mark.parametrize("method", ["ppo", "sac"])
def test_neural_policy_masks_and_updates(method):
    import torch

    from studies.neural import Agent

    agent = Agent(method, 9)
    state = State("cup", 0, 0.97, 0.10)
    assert agent.choose(state, ("push",))[0] == "push"
    before = [p.detach().clone() for p in agent.actor.parameters()]
    action, _, _ = agent.choose(state, ("top", "side"))
    agent.update(
        [
            dict(
                state=state.key(("top", "side")),
                action=action,
                reward=1.0,
                terminal=True,
            )
        ]
    )
    assert any(
        not torch.equal(x, y)
        for x, y in zip(before, agent.actor.parameters(), strict=True)
    )
    assert all(torch.isfinite(p).all() for p in agent.actor.parameters())


def test_bundled_experiments():
    from studies.verify import main

    main()
