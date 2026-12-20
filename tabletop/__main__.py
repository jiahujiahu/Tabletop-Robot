"""Run from the Tabletop-Robot root with python -m tabletop."""

import argparse
from datetime import datetime
from pathlib import Path

from .config import LAYOUTS, OBJECTS, POLICIES, ROOT, Settings, cases


def parser():
    p = argparse.ArgumentParser(description="Tabletop-Robot V4 | PyBullet simulation")
    sub = p.add_subparsers(dest="command", required=True)
    for name in ("demo", "benchmark", "train-rl"):
        s = sub.add_parser(name)
        s.add_argument(
            "--config",
            type=Path,
            help="YAML controller settings. Explicit flags take precedence.",
        )
        s.add_argument("--planner", choices=["direct", "rrt", "star", "shortcut"])

        s.add_argument(
            "--out",
            type=Path,
            help="Fresh run directory (default outputs/<timestamp>)",
        )
        s.add_argument("--weights", type=Path, help="YOLO best.pt from the repository")
        s.add_argument(
            "--model", type=Path, help="Custom forest.json or q.json for one policy"
        )
        s.add_argument(
            "--pool",
            type=int,
            default=None,
            help="Number of feasible plans to score per mode",
        )
        s.add_argument(
            "--hand-clearance-mm",
            type=float,
            default=None,
            help="Extra space between the target and non-finger links (0–20 mm)",
        )
        s.add_argument("--side-budget", type=int, default=None)
        s.add_argument(
            "--screening",
            choices=("initial", "buffered"),
            default=None,
            help="Use initial only to reproduce the development and training runs",
        )
        s.add_argument(
            "--rrt-iterations", type=int, default=None, help="0 disables carry detours"
        )
        s.add_argument(
            "--retries",
            type=int,
            default=None,
            help="Guarded physical regrasp attempts (0–2)",
        )
        s.add_argument(
            "--randomize",
            action="store_true",
            help="Also vary mass, friction and adaptive clearance",
        )
        s.add_argument(
            "--images",
            action="store_true",
            help="Save simulated RGB frames and detection boxes",
        )
        if name == "demo":
            s.add_argument(
                "--gif",
                action="store_true",
                help="Save an accelerated replay from the simulation",
            )
            s.add_argument(
                "--trial",
                type=int,
                default=1,
                help="One-based draw within a seed (1–1000)",
            )
            s.add_argument("--object", choices=OBJECTS, default="bottle")
            s.add_argument("--layout", choices=LAYOUTS, default="multi")
            s.add_argument("--seed", type=int, default=1076)
            s.add_argument("--policy", choices=POLICIES, default="ml")
        else:
            s.add_argument(
                "--seeds",
                nargs="+",
                type=int,
                default=list(range(3201, 3207))
                if name == "train-rl"
                else list(range(5101, 5107)),
            )
            s.add_argument(
                "--trials", type=int, default=1, help="Draws per object per seed"
            )
            s.add_argument(
                "--objects", nargs="+", choices=OBJECTS, default=list(OBJECTS)
            )
            s.add_argument(
                "--layouts",
                nargs="+",
                choices=LAYOUTS,
                default=list(LAYOUTS[:-1]) if name == "train-rl" else list(LAYOUTS),
            )
            if name == "benchmark":
                s.add_argument(
                    "--policies", nargs="+", choices=POLICIES, default=list(POLICIES)
                )
            else:
                s.add_argument("--learning-seed", type=int, default=2026)
                s.add_argument("--replay", type=int, default=6)
    t = sub.add_parser("train-ml")
    t.add_argument("--data", type=Path, default=ROOT / "data")
    t.add_argument("--holdout", type=int, default=1079)
    t.add_argument("--out", type=Path, required=True, help="New JSON file")
    s = sub.add_parser("summarize")
    s.add_argument("directory", type=Path)
    s = sub.add_parser("combine", help="Merge paired runs with strict scene matching")
    s.add_argument("directories", nargs="+", type=Path)
    s.add_argument("--out", type=Path, required=True)
    return p


def controller_settings(args):
    values = {}
    if args.config:
        import yaml

        try:
            values = yaml.safe_load(args.config.read_text(encoding="utf8"))
        except yaml.YAMLError as exc:
            raise ValueError(f"Invalid YAML in {args.config}") from exc
        allowed = set(Settings.__annotations__) - {"image_log", "record_gif"}
        if not isinstance(values, dict) or not set(values) <= allowed:
            raise ValueError("Expected a mapping of known controller settings")
    for key in (
        "planner",
        "pool",
        "side_budget",
        "retries",
        "rrt_iterations",
        "screening",
    ):
        if getattr(args, key) is not None:
            values[key] = getattr(args, key)
    if args.hand_clearance_mm is not None:
        values["hand_clearance_m"] = args.hand_clearance_mm / 1000
    return Settings(
        **values, image_log=args.images, record_gif=getattr(args, "gif", False)
    )


def main():
    p = parser()
    a = p.parse_args()
    if a.command == "train-ml":
        from .learn import save, train

        model = train(a.data, a.holdout)
        save(a.out, model)
        print(
            f"Saved {a.out} ({len(model['trees'])} trees, {model['training_rows']} training samples)"
        )
        print(
            f"Validation accuracy {model['validation_accuracy']:.1%} (n={model['validation_rows']})"
        )
        return
    if a.command == "summarize":
        from .records import analyze

        summary = analyze(a.directory)
    elif a.command == "combine":
        from .records import combine

        summary = combine(a.directories, a.out)
    else:
        from .experiments import batch

        out = a.out or ROOT / "outputs" / datetime.now().strftime("%Y%m%d_%H%M%S_%f")
        if out.exists():
            p.error(f"{out} already exists. Set --out to a new directory.")
        if a.command == "demo":
            scenes = (
                scene
                for scene in cases(
                    [a.seed], a.trial, [a.object], [a.layout], a.randomize
                )
                if scene.trial == a.trial
            )
            kinds = [a.policy]
        else:
            scenes = cases(a.seeds, a.trials, a.objects, a.layouts, a.randomize)
            kinds = getattr(a, "policies", ["rl"])
        if getattr(a, "replay", 0) < 0:
            p.error("--replay must be 0 or greater")
        try:
            cfg = controller_settings(a)
            scenes = list(scenes)
        except ValueError as exc:
            p.error(str(exc))
        if len(kinds) != len(set(kinds)):
            p.error("Specify each policy only once")
        if a.model and (len(kinds) != 1 or kinds[0] == "geometry"):
            p.error("--model requires a single policy (ml or rl)")
        if getattr(a, "learning_seed", 0) < 0:
            p.error("--learning-seed must be nonnegative")
        print(f"Run directory: {out}", flush=True)
        summary = batch(
            out,
            scenes,
            cfg,
            kinds,
            a.weights,
            train=a.command == "train-rl",
            seed=getattr(a, "learning_seed", 2026),
            model_file=a.model,
            replay=getattr(a, "replay", 6),
        )
    if a.command == "demo":
        return
    print("Policy     Layout     Passed   First try   Recovered   Obstacle contacts")
    for r in summary:
        passed = f"{r['successes']}/{r['n']}"
        print(
            f"{r['policy']:<10} {r['layout']:<10} {passed:<8} {r['first_pass']:<11} "
            f"{r['recovered']:<11} {r['obstacle_contacts']}"
        )


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError) as exc:
        raise SystemExit(f"tabletop: {exc}") from exc
