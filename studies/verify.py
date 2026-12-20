"""Audit the follow-up data and compare derived tables without rewriting them."""

import json
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from tabletop.config import MODELS, ROOT, cases
from tabletop.experiments import digest
from tabletop.records import key, read_run

from .analysis import CONTACTS, verified, write_tables


def check_follow_up(root):
    rows, meta = verified(root / "tilt")
    control, base = verified(root / "tilt_control")
    if (
        base["cases"] != meta["cases"]
        or base["model_sha256"] != meta["model_sha256"]
        or base["settings"] != {**meta["settings"], "compensate_tilt": False}
        or any(r["success"] for r in control)
        or not all(r["success"] for r in rows)
    ):
        raise ValueError("Unmatched tilted-box rechecks")
    reference, _ = read_run(root / "holdout")
    failed = {key(r) for r in reference if r["policy"] == "ml" and not r["success"]}
    if (
        meta["training"]
        or meta["policies"] != ["ml"]
        or not meta["settings"]["compensate_tilt"]
        or meta["model_sha256"] != {"ml": digest(MODELS / "forest.json")}
        or {key(r) for r in rows} != failed
        or len(rows) != 2
    ):
        raise ValueError("Tilt rechecks must match the two failed forest scenes")
    for r in rows:
        if not any(e["event"] == "release_prediction" for e in r["events"]):
            raise ValueError("Missing tilt prediction")
    moving = json.loads((root / "planning/moving/fixture.json").read_text())
    if (
        not moving["fixture"]["moving"]
        or moving["success"]
        or any(moving[k] for k in CONTACTS)
        or not any(e["event"] == "proximity_stop" for e in moving["events"])
    ):
        raise ValueError("Expected pre-contact stop in moving obstacle fixture")


def check_smoke(root):
    for method in ("ppo", "sac"):
        folder = root / "neural" / method
        run = json.loads((folder / "settings.json").read_text())
        if (
            not run["smoke"]
            or run["method"] != method
            or run["detector"] != digest(MODELS / "best.pt")
        ):
            raise ValueError(f"Wrong settings for {method}")
        if set(run["train"]) & set(run["test"]):
            raise ValueError("Neural policy test scenes overlap training")
        for split in ("train", "test"):
            records = list(
                map(json.loads, (folder / f"{split}.jsonl").read_text().splitlines())
            )
            scenes = list(
                cases(
                    [run[split][0]],
                    1,
                    layouts=["single", "multi", "blocked", "clear"],
                    randomized=True,
                )
            )
            expected = [scenes[0], scenes[2]] if split == "train" else scenes[:1]
            if len(records) != len(expected):
                raise ValueError("Incomplete neural rollout")
            for case, row in zip(expected, records, strict=True):
                if (
                    row["policy"] != method
                    or row["status"] != "complete"
                    or any(row[k] != v for k, v in case.row().items())
                ):
                    raise ValueError("Unmatched neural rollout")


def check_tables(root):
    with TemporaryDirectory() as tmp:
        write_tables(root, tmp)
        for path in Path(tmp).glob("*.csv"):
            if path.read_text() != (root / "summary" / path.name).read_text():
                raise ValueError(f"Stale table: {path.name}")


def main():
    root = ROOT / "results"
    check_tables(root)
    check_follow_up(root)
    check_smoke(root)
    for name in ("bottle", "push", "detour", "recovery"):
        with Image.open(ROOT / "demos" / f"{name}.gif") as gif:
            if gif.n_frames < 2:
                raise ValueError(f"Missing replay frames for {name}")
            gif.seek(gif.n_frames - 1)
            gif.load()
    print(
        "Verified matched runs, Q updates, planner fixtures, rechecks and four replays."
    )


if __name__ == "__main__":
    main()
