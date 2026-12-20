"""Auditable trial files and strict paired summaries. Standard library only."""

import csv
import json
from collections import defaultdict
from math import isfinite
from pathlib import Path
from statistics import mean


def write_json(file, value):
    with Path(file).open("x", encoding="utf8") as f:
        json.dump(value, f, indent=2, allow_nan=False)
        f.write("\n")


def dump_csv(path, rows):
    with Path(path).open("x", encoding="utf8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def key(rec):
    return tuple(rec[k] for k in ("seed", "trial", "name", "layout"))


def verify(rows, meta):
    cases = meta["cases"]
    expected = {(key(c), p): c for c in cases for p in meta["policies"]}
    if not expected or len(expected) != len(cases) * len(meta["policies"]):
        raise ValueError("Empty or duplicated plan")
    seen = set()
    for r in rows:
        k = (key(r), r["policy"])
        if (
            k in seen
            or k not in expected
            or any(r[f] != v for f, v in expected[k].items())
        ):
            raise ValueError(f"Wrong or duplicate condition {k}")
        seen.add(k)
        if r["status"] != "complete" or any(
            type(r[f]) is not bool
            for f in (
                "success",
                "obstacle_contact",
                "arm_contact",
                "table_contact",
                "payload_contact",
                "push_verified",
                "target_correct",
                "placement_success",
                "push_started",
                "push_physical",
                "push_contact",
                "on_table",
                "released",
                "lifted",
                "transported",
                "first_attempt_success",
                "recovered_success",
            )
        ):
            raise ValueError(f"Incomplete trial {k}")
        if any(
            type(r[field]) is not int or r[field] < 0
            for field in ("attempts", "observations", "retries")
        ):
            raise ValueError(f"Invalid trial counters {k}")
        if r["attempts"] > r["retries"] + 1 or r["retries"] > r["attempts"]:
            raise ValueError(f"Inconsistent attempt count {k}")
        if (
            r["push_contact"]
            and not r["push_started"]
            or r["push_physical"]
            and not r["push_contact"]
        ):
            raise ValueError(f"Inconsistent push sequence {k}")
        if r["placement_success"] and (
            type(r["error_xy_m"]) not in (float, int)
            or not isfinite(r["error_xy_m"])
            or not 0 <= r["error_xy_m"] < 0.04
            or not r["on_table"]
            or not r["released"]
        ):
            raise ValueError(f"Invalid placement {k}")
        if r["success"] and r["stage"] != "complete":
            raise ValueError(f"Success at unfinished stage {k}")
        if r["push_verified"] and not all(
            r[f] for f in ("push_started", "push_physical", "push_contact")
        ):
            raise ValueError("Inconsistent push flags")
        if r["push_started"] and r["layout"] not in ("clear", "blocked"):
            raise ValueError("Unexpected physical push")
        if r["first_attempt_success"] != (r["success"] and r["attempts"] == 1) or (
            r["recovered_success"] != (r["success"] and r["attempts"] > 1)
        ):
            raise ValueError("Inconsistent recovery accounting")
        if r["success"] and (
            not all(
                r[f]
                for f in (
                    "target_correct",
                    "observations",
                    "attempts",
                    "lifted",
                    "transported",
                    "placement_success",
                    "on_table",
                    "released",
                )
            )
            or any(
                r[f]
                for f in (
                    "table_contact",
                    "obstacle_contact",
                    "arm_contact",
                    "payload_contact",
                )
            )
            or (r["push_started"] and not r["push_verified"])
            or r["error"]
            or not 0 <= r["error_xy_m"] < 0.04
        ):
            raise ValueError(f"Inconsistent success {k}")
    if seen != expected.keys():
        raise ValueError(
            f"Incomplete run, missing {len(expected) - len(seen)} conditions"
        )


def summaries(rows):
    groups = defaultdict(list)
    for r in rows:
        groups[r["policy"], r["layout"]].append(r)
        if r["layout"] != "control":
            groups[r["policy"], "tasks"].append(r)
    for (policy, layout), g in sorted(groups.items()):
        ok = [r for r in g if r["success"]]
        yield dict(
            policy=policy,
            layout=layout,
            n=len(g),
            successes=len(ok),
            success_pct=round(100 * len(ok) / len(g), 2),
            first_pass=sum(r["first_attempt_success"] for r in g),
            retries=sum(r["retries"] for r in g),
            recovered=sum(r["recovered_success"] for r in g),
            push_started=sum(r["push_started"] for r in g),
            push_verified=sum(r["push_verified"] for r in g),
            obstacle_contacts=sum(r["obstacle_contact"] for r in g),
            table_contacts=sum(r["table_contact"] for r in g),
            arm_contacts=sum(r["arm_contact"] for r in g),
            payload_contacts=sum(r["payload_contact"] for r in g),
            rrt_connected=sum(r["rrt_connected"] for r in g),
            rrt_calls=sum(r["rrt_calls"] for r in g),
            rrt_executed=sum(r["rrt_executed"] for r in g),
            mean_success_xy_mm=round(mean(r["error_xy_m"] for r in ok) * 1000, 2)
            if ok
            else None,
            mean_candidates=round(mean(r["candidates"] for r in g), 2),
            mean_seconds=round(mean(r["seconds"] for r in g), 3),
        )


def read_run(directory):
    d = Path(directory)
    meta = json.loads((d / "manifest.json").read_text(encoding="utf8"))
    with (d / "episodes.jsonl").open(encoding="utf8") as f:
        rows = [json.loads(line) for line in f]
    verify(rows, meta)
    return rows, meta


def analyze(directory, export=False):
    d = Path(directory)
    rows, meta = read_run(d)
    summary = list(summaries(rows))
    if export:
        for filename, table in tables(rows, meta, summary):
            dump_csv(d / filename, table)
    return summary


def tables(rows, meta, summary):
    """Generate the same tables for both export and verification."""
    flat = []
    for r in rows:
        z = {
            k: v
            for k, v in r.items()
            if k not in ("events", "transitions", "obstacles", "decision_trace")
        }
        z["actions"] = " > ".join(r["decision_trace"])
        flat.append(z)
    yield "trials.csv", flat
    yield "summary.csv", summary
    if len(meta["policies"]) > 1:
        paired = {}
        for r in rows:
            a = paired.setdefault(
                key(r), {k: r[k] for k in ("seed", "trial", "name", "layout")}
            )
            a[r["policy"]] = "PASS" if r["success"] else r["stage"] + " / " + r["error"]
        yield "paired.csv", list(paired.values())


def combine(directories, out):
    """Join only compatible complete non-training runs. Keep every failure."""
    cases, policies, models, seen_seeds, rows = {}, {}, {}, {}, []
    shared = None
    for directory in directories:
        d = Path(directory)
        meta = json.loads((d / "manifest.json").read_text(encoding="utf8"))
        if meta["training"]:
            raise ValueError("Keep training separate from evaluation")
        common = {
            k: meta[k]
            for k in (
                "version",
                "settings",
                "weights_sha256",
                "dependencies",
                "packages",
                "python",
            )
        }
        # Older manifests have no source hashes. Never mix those with a hashed run.
        if "source_sha256" in meta:
            common["source_sha256"] = meta["source_sha256"]
        if shared is not None and common != shared:
            raise ValueError(
                "Cannot combine different settings, versions or checkpoints"
            )
        shared = common
        for c in meta["cases"]:
            if cases.setdefault(key(c), c) != c:
                raise ValueError(f"Scene mismatch {key(c)}")
        for policy in meta["policies"]:
            policies[policy] = None
            seen_seeds.setdefault(policy, set()).update(
                meta["training_seed_overlap"][policy]
            )
        for name, h in meta["model_sha256"].items():
            if models.setdefault(name, h) != h:
                raise ValueError(f"Different {name} models")
        with (d / "episodes.jsonl").open(encoding="utf8") as f:
            block = [json.loads(line) for line in f]
        verify(block, meta)
        rows.extend(block)
    if not shared:
        raise ValueError("No runs to combine")
    merged = dict(
        **shared,
        training=False,
        policies=list(policies),
        cases=list(cases.values()),
        training_seed_overlap={k: sorted(s) for k, s in seen_seeds.items()},
        model_sha256=models,
    )
    verify(rows, merged)
    dest = Path(out)
    dest.mkdir(parents=True, exist_ok=False)
    write_json(dest / "manifest.json", merged)
    with (dest / "episodes.jsonl").open("x", encoding="utf8") as f:
        for row in sorted(rows, key=lambda r: (key(r), r["policy"])):
            f.write(json.dumps(row, allow_nan=False, separators=(",", ":")) + "\n")
    return analyze(dest, True)
