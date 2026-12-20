"""Simulation runner. The output folder must be new. Each episode is flushed separately."""

import hashlib
import json
import platform
from dataclasses import asdict
from importlib.metadata import version
from pathlib import Path

from . import __version__
from .config import MODELS, ROOT
from .learn import save
from .policy import Policy
from .records import analyze, write_json


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def batch(
    output,
    scenes,
    settings,
    kinds=("geometry",),
    weights=None,
    train=False,
    seed=2026,
    model_file=None,
    replay=6,
):
    import torch

    from .episode import run, v

    torch.set_num_threads(1)
    scenes = list(scenes)
    if not scenes or not kinds or len(set(kinds)) != len(kinds):
        raise ValueError(
            "Expected at least one scene and a nonempty list of unique policies"
        )
    if train and list(kinds) != ["rl"]:
        raise ValueError("Train only an RL policy")
    if model_file and (len(kinds) != 1 or kinds[0] == "geometry"):
        raise ValueError("--model requires a single policy (ml or rl)")
    policies = [Policy(k, model_file, train, seed) for k in kinds]
    weights = (
        Path(weights) if weights else ROOT / "mie1075_results/detect/weights/best.pt"
    )
    if not weights.is_file():
        raise FileNotFoundError(
            f"YOLO weights not found at {weights}. Set --weights to the path to best.pt."
        )
    detector = v.YOLO(str(weights))
    out = Path(output)
    out.mkdir(parents=True, exist_ok=False)
    meta = dict(
        version=__version__,
        training=train,
        seed=seed,
        settings=asdict(settings),
        policies=list(kinds),
        cases=[c.row() for c in scenes],
        weights_sha256=digest(weights),
        packages={
            name: version(name)
            for name in ("numpy", "torch", "ultralytics", "pybullet", "Pillow")
        },
        python=platform.python_version(),
        model_sha256={},
        source_sha256={
            f.name: digest(f) for f in sorted(Path(__file__).parent.glob("*.py"))
        },
        dependencies={
            p.name: digest(p)
            for p in ROOT.glob("mie1075*.py")
            if p.name
            in {
                "mie1075_batch_trials.py",
                "mie1075_make_dataset.py",
                "mie1075_perception_push.py",
                "mie1075_extended_trials.py",
                "mie1075_adaptive_manipulation_v2.py",
            }
        },
        training_seed_overlap={
            p.kind: sorted({c.seed for c in scenes} & p.training_seeds)
            for p in policies
        },
    )
    for p in policies:
        if p.kind != "geometry" and (not train or model_file):
            meta["model_sha256"][p.kind] = digest(
                model_file or MODELS / ("forest.json" if p.kind == "ml" else "q.json")
            )
    write_json(out / "manifest.json", meta)
    transitions = []
    with (out / "episodes.jsonl").open("x", encoding="utf8") as f:
        for i, c in enumerate(scenes):
            for policy in policies:
                if train:
                    policy.epsilon = 0.35 - 0.30 * i / max(1, len(scenes) - 1)
                images = (
                    out / "images" / f"{c.uid}_{policy.kind}"
                    if settings.image_log or settings.record_gif
                    else None
                )
                record = run(c, settings, detector, policy, images)
                record["epsilon"] = policy.epsilon
                f.write(
                    json.dumps(record, allow_nan=False, separators=(",", ":")) + "\n"
                )
                f.flush()
                if train:
                    transitions.extend(record["transitions"])
                actions = " -> ".join(record["decision_trace"]) or "no action"
                if record["success"]:
                    outcome = f"placed, XY error {record['error_xy_m'] * 1000:.2f} mm"
                else:
                    outcome = f"stopped at {record['stage']}: {record['error']}"
                print(
                    f"[{i + 1}/{len(scenes)}] {policy.kind} {c.uid} | {actions} | {outcome}",
                    flush=True,
                )
    summary = analyze(out, True)
    if train:
        if not transitions:
            raise ValueError(
                "No actions were recorded. Check episodes.jsonl for rejected scenes."
            )
        import numpy as np

        rng = np.random.default_rng(seed + 123)
        table = policies[0].table
        for _ in range(replay):
            for i in rng.permutation(len(transitions)):
                r = transitions[i]
                table.update(
                    r["state"],
                    r["action"],
                    r["reward"],
                    r["next_state"],
                    r["next_actions"],
                )
        model = table.export()
        model.update(
            training_seeds=sorted(
                {c.seed for c in scenes} | policies[0].training_seeds
            ),
            episodes=len(scenes),
            new_transitions=len(transitions),
            replay_passes=replay,
            seed=seed,
        )
        save(out / "q.json", model)
    return summary
