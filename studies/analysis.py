"""Summarize complete runs. A scene seed is the unit of replication."""

import csv
import json
from collections import defaultdict
from dataclasses import asdict
from itertools import product
from math import sqrt
from pathlib import Path
from statistics import mean

from tabletop.config import MODELS, Settings, cases
from tabletop.experiments import digest
from tabletop.records import key, read_run
from tabletop.verify import check_exports, reproduce_q

from .prefix import checkpoint
from .run import BASE, HOLDOUT, LEARNING_SEEDS, METHODS, RADII, ablations

CONTACTS = ("arm_contact", "table_contact", "obstacle_contact", "payload_contact")


def wilson(hits, total):
    if not 0 <= hits <= total or total == 0:
        raise ValueError("Expected a nonempty binomial sample")
    z = 1.95996398454
    p = hits / total
    center = (hits + z * z / 2) / (total + z * z)
    half = z * sqrt(total * p * (1 - p) + z * z / 4) / (total + z * z)
    return max(0, center - half), min(1, center + half)


def paired(a, b):
    """Exact two-sided sign flips by seed. Keep all layouts in a seed together."""
    if not a or a.keys() != b.keys():
        raise ValueError("Unmatched scene keys")
    deltas = defaultdict(int)
    wins = losses = 0
    for scene, row in a.items():
        other = b[scene]
        change = int(row["success"]) - int(other["success"])
        wins += change > 0
        losses += change < 0
        deltas[scene[0]] += change
    active = [d for d in deltas.values() if d]
    if len(active) > 20:
        raise ValueError("Too many nonzero seed blocks for exact enumeration")
    observed = abs(sum(active))
    extreme = sum(
        abs(sum(x * y for x, y in zip(active, signs, strict=True))) >= observed
        for signs in product((-1, 1), repeat=len(active))
    )
    return dict(
        pairs=len(a),
        wins=wins,
        losses=losses,
        delta_pp=100 * (wins - losses) / len(a),
        seed_sign_p=extreme / 2 ** len(active),
    )


def metrics(rows):
    ok = [r for r in rows if r["success"]]
    return dict(
        n=len(rows),
        placed=len(ok),
        success_pct=100 * len(ok) / len(rows),
        first_pass=sum(r["first_attempt_success"] for r in rows),
        retries=sum(r["retries"] for r in rows),
        recovered=sum(r["recovered_success"] for r in rows),
        contact_flags=sum(any(r[k] for k in CONTACTS) for r in rows),
        mean_attempts=mean(r["attempts"] for r in rows),
        mean_search_s=mean(r["planning_s"] for r in rows),
        mean_candidates=mean(r["candidates"] for r in rows),
        mean_error_mm=1000 * mean(r["error_xy_m"] for r in ok) if ok else None,
    )


def verified(path):
    check_exports(path)
    rows, meta = read_run(path)
    if meta["weights_sha256"] != digest(MODELS / "best.pt"):
        raise ValueError(f"Detector mismatch in {path}")
    if not meta["training"]:
        if any(meta["training_seed_overlap"].values()) or any(
            r["epsilon"] != 0 for r in rows
        ):
            raise ValueError(f"Training or exploration in {path}")
    return rows, meta


def compare_holdout(path):
    rows, meta = verified(path)
    planned = list(
        cases(
            HOLDOUT, 1, layouts=["single", "multi", "blocked", "clear"], randomized=True
        )
    )
    expected = {key(c.row()): c.row() for c in planned}
    if (
        {key(c): c for c in meta["cases"]} != expected
        or meta["training"]
        or set(meta["policies"]) != {"geometry", "ml", "rl"}
    ):
        raise ValueError("Wrong holdout design")
    if Settings(**meta["settings"]) != BASE or meta["model_sha256"] != {
        "ml": digest(MODELS / "forest.json"),
        "rl": digest(MODELS / "q.json"),
    }:
        raise ValueError("Holdout margin or weights changed")
    groups = {
        p: {key(r): r for r in rows if r["policy"] == p} for p in meta["policies"]
    }
    counts = []
    for name, g in groups.items():
        clean = sum(
            all(r["success"] for k, r in g.items() if k[0] == seed) for seed in HOLDOUT
        )
        lo, hi = wilson(clean, len(HOLDOUT))
        counts.append(
            dict(
                policy=name,
                **metrics(g.values()),
                perfect_seeds=clean,
                seeds=len(HOLDOUT),
                lower95=lo,
                upper95=hi,
            )
        )
    contrasts = [
        dict(
            policy=name,
            reference="geometry",
            **paired(groups[name], groups["geometry"]),
        )
        for name in ("ml", "rl")
    ]
    return counts, contrasts


def compare_switches(folder):
    output = []
    for name, scenes, config in ablations():
        rows, meta = verified(folder / name)
        if (
            asdict(Settings(**meta["settings"])) != asdict(config)
            or meta["cases"] != [s.row() for s in scenes]
            or meta["policies"] != ["ml"]
            or meta["model_sha256"] != {"ml": digest(MODELS / "forest.json")}
            or meta["training"]
        ):
            raise ValueError(f"Incorrect ablation design: {name}")
        variant = {key(r): r for r in rows}
        if name == "full":
            baseline = variant
        reference = {k: baseline[k] for k in variant}
        output.append(
            dict(
                variant=name,
                **metrics(rows),
                full_placed=sum(r["success"] for r in reference.values()),
                **paired(variant, reference),
            )
        )
    return output


def compare_planners(folder):
    output = []
    for radius in RADII:
        for method in METHODS:
            r = json.loads((folder / f"{method}_{radius}/fixture.json").read_text())
            fixture = r["fixture"]
            if (
                fixture["radius_m"] != radius / 1000
                or fixture["settings"]["planner"] != method
                or r["weights_sha256"] != digest(MODELS / "best.pt")
                or fixture["moving"]
                or r["seed"] != 1076
            ):
                raise ValueError("Fixture does not match planner comparison")
            contacts = any(r[k] for k in CONTACTS)
            if r["success"] and (
                contacts or not r["placement_success"] or r["stage"] != "complete"
            ):
                raise ValueError("Inconsistent fixture success")
            output.append(
                dict(
                    radius_mm=radius,
                    planner=method,
                    success=r["success"],
                    detour=r["rrt_executed"],
                    contact=contacts,
                    search_s=r["planning_s"],
                    carry_rad=r["carry_cost_rad"] if r["transported"] else None,
                    candidates=r["candidates"],
                    stage=r["stage"],
                    reason=r["error"],
                )
            )
    return output


def training_runs(folder):
    rows = []
    for seed in LEARNING_SEEDS:
        root = folder / str(seed)
        train, meta = verified(root / "train")
        test, held = verified(root / "test")
        model = root / "train/q.json"
        if (
            not meta["training"]
            or held["training"]
            or meta["seed"] != seed
            or {r["seed"] for r in train} != {3301, 3302}
            or {r["seed"] for r in test} != {3401}
            or held["model_sha256"] != {"rl": digest(model)}
        ):
            raise ValueError("Invalid train/test split or checkpoint")
        reproduce_q(root / "train", json.loads(model.read_text()))
        short, early = verified(root / "early/test")
        prefix = root / "early/q.json"
        if (
            early["training"]
            or early["model_sha256"] != {"rl": digest(prefix)}
            or json.loads(prefix.read_text()) != checkpoint(root / "train")
            or early["cases"] != held["cases"]
            or len(test) != 8
            or len(train) != 16
            or any(Settings(**cfg["settings"]) != BASE for cfg in (early, meta, held))
        ):
            raise ValueError("Unmatched checkpoint comparison")
        rows.append(
            dict(
                learning_seed=seed,
                early_placed=sum(r["success"] for r in short),
                early_candidates=mean(r["candidates"] for r in short),
                training_episodes=len(train),
                training_placed=sum(r["success"] for r in train),
                **metrics(test),
            )
        )
    return rows


def tables(root):
    counts, contrasts = compare_holdout(root / "holdout")
    return {
        "holdout": counts,
        "paired": contrasts,
        "switches": compare_switches(root / "ablation"),
        "planners": compare_planners(root / "planning"),
        "learning": training_runs(root / "q_repeats"),
    }


def write_tables(root, destination):
    destination = Path(destination)
    destination.mkdir(parents=True, exist_ok=True)
    for name, rows in tables(root).items():
        with (destination / f"{name}.csv").open("w", encoding="utf8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=rows[0].keys(), lineterminator="\n")
            writer.writeheader()
            for row in rows:
                writer.writerow(
                    {
                        k: round(v, 6) if isinstance(v, float) else v
                        for k, v in row.items()
                    }
                )
