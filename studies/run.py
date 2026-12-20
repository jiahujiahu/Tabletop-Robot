"""Run paired controls in separate folders so their baselines cannot be pooled."""

import argparse
from dataclasses import replace
from pathlib import Path

from tabletop.config import ROOT, Settings, cases
from tabletop.experiments import batch, digest
from tabletop.records import write_json

HOLDOUT = tuple(range(6101, 6113))
ABLATION = tuple(range(6201, 6205))
BASE = Settings(hand_clearance_m=0.003)
METHODS = ("direct", "rrt", "star", "shortcut")
RADII = (10, 14, 18)
LEARNING_SEEDS = (11, 29, 47)


def ablations():
    """Run only the scenes that can exercise a switch. Reuse the same camera draws."""
    bottle = list(cases(ABLATION, 1, ["bottle"], ["multi"], True))
    box = list(cases(ABLATION, 1, ["box"], ["blocked"], True))
    common = bottle + box
    yield "full", common, BASE
    yield "no_recovery", common, replace(BASE, retries=0)
    yield "first_feasible", common, replace(BASE, rank_grasps=False)
    yield "no_test_lift", bottle, replace(BASE, bottle_test=False)
    yield "no_margin", common, replace(BASE, hand_clearance_m=0.0)
    yield "no_push", box, replace(BASE, allow_push=False)
    yield "no_detours", common, replace(BASE, planner="direct")
    yield "noisy_camera", common, replace(BASE, rgb_sigma=12, depth_sigma_mm=4)
    yield "shape_shift", common, replace(BASE, shape_variant=True)


def fixtures(folder):
    import torch
    from ultralytics import YOLO

    from tabletop.detour import exercise

    torch.set_num_threads(1)
    weights = ROOT / "models/best.pt"
    model = YOLO(str(weights))
    for radius in RADII:
        for method in METHODS:
            dest = folder / f"{method}_{radius}"
            data = exercise(model, dest, planner=method, radius=radius / 1000)
            data["weights_sha256"] = digest(weights)
            write_json(dest / "fixture.json", data)
            print(dest, data["success"], data["error"], flush=True)
    dest = folder / "moving"
    data = exercise(model, dest, moving=True)
    data["weights_sha256"] = digest(weights)
    write_json(dest / "fixture.json", data)


def repeat_q(folder, seed):
    train = list(
        cases(
            [3301, 3302],
            1,
            layouts=["single", "multi", "clear", "blocked"],
            randomized=True,
        )
    )
    batch(folder / "train", train, BASE, ["rl"], train=True, seed=seed)
    test = list(
        cases(
            [3401], 1, layouts=["single", "multi", "clear", "blocked"], randomized=True
        )
    )
    batch(folder / "test", test, BASE, ["rl"], model_file=folder / "train/q.json")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("study", choices=("holdout", "ablation", "planning", "q"))
    parser.add_argument("--out", type=Path, required=True, help="Fresh study folder")
    parser.add_argument("--only", help="One ablation name or Q-learning seed")
    args = parser.parse_args()
    out = args.out
    if args.only and args.study not in ("ablation", "q"):
        parser.error("--only requires ablation or q")
    if args.study == "holdout":
        scenes = cases(
            HOLDOUT, 1, layouts=["single", "multi", "blocked", "clear"], randomized=True
        )
        batch(out, scenes, BASE, ["geometry", "ml", "rl"])
    elif args.study == "planning":
        fixtures(out)
    elif args.study == "ablation":
        runs = {name: (scenes, settings) for name, scenes, settings in ablations()}
        if args.only and args.only not in runs:
            parser.error(f"Select from {', '.join(runs)}")
        for name, (scenes, settings) in runs.items():
            if not args.only or args.only == name:
                batch(out / name, scenes, settings, ["ml"])
    else:
        if args.only and args.only not in map(str, LEARNING_SEEDS):
            parser.error(f"Select from {LEARNING_SEEDS}")
        for seed in LEARNING_SEEDS:
            if not args.only or args.only == str(seed):
                repeat_q(out / str(seed), seed)


if __name__ == "__main__":
    main()
