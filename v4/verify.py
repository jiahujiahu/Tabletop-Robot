"""Check local V3 integration and independently reproduce the shipped learning trace."""

import csv
import json
from pathlib import Path

from .config import MODELS, ROOT
from .experiments import digest
from .policy import QTable
from .records import read_run, summaries, tables

EVIDENCE = Path(__file__).resolve().parent / "evidence"


def check_installation():
    manifest = json.loads(
        (EVIDENCE / "training" / "manifest.json").read_text(encoding="utf8")
    )
    expected = {
        **manifest["dependencies"],
        "mie1075_results/detect/weights/best.pt": manifest["weights_sha256"],
    }
    missing = []
    changed = []
    for name, expected_hash in expected.items():
        path = ROOT / name
        if not path.is_file():
            missing.append(name)
        elif digest(path) != expected_hash:
            changed.append(name)
    if missing:
        raise FileNotFoundError(
            "Place v4 inside the existing Tabletop-Robot checkout. Missing: "
            + ", ".join(missing)
        )
    return changed


def reproduce_q(directory, model):
    # Recreate the original online updates in temporal order, then repeat the
    # fixed number of shuffled replay passes on the actual recorded transitions.
    import numpy as np

    meta = json.loads((directory / "manifest.json").read_text(encoding="utf8"))
    if not meta["training"] or meta["model_sha256"]:
        raise ValueError("Verification expects a fresh Q-learning run")
    table = QTable(alpha=model["alpha"], gamma=model["gamma"])
    samples = []

    def update(t):
        return table.update(
            t["state"], t["action"], t["reward"], t["next_state"], t["next_actions"]
        )

    with (directory / "episodes.jsonl").open(encoding="utf8") as stream:
        for line in stream:
            episode = json.loads(line)
            seq = episode["transitions"]
            for i, t in enumerate(seq):
                if t["terminal"] != (i + 1 == len(seq)):
                    raise ValueError("Invalid transition boundary")
                if not t["terminal"] and t["next_state"] != seq[i + 1]["state"]:
                    raise ValueError("Broken state transition")
                if abs(update(t) - t["updated_q"]) > 1e-10:
                    raise ValueError("Recorded online Q update does not match")
                samples.append(t)
    rng = np.random.default_rng(meta["seed"] + 123)
    for _ in range(model["replay_passes"]):
        for index in rng.permutation(len(samples)):
            update(samples[index])
    if len(samples) != model["new_transitions"] or table.visits != model["visits"]:
        raise ValueError("Unexpected transition count")
    if table.q != model["q"]:
        raise ValueError("Learned Q table differs from recorded transitions")
    return len(samples)


def main():
    changes = check_installation()
    if changes:
        raise ValueError("Base file or checkpoint mismatch: " + ", ".join(changes))
    print("Base files and YOLO weights match.")
    trial_dir = EVIDENCE / "benchmark"
    train_dir = EVIDENCE / "training"
    for d in (
        "development",
        "training",
        "recheck_boxes",
        "recheck_bottles",
        "demo",
        "clearance_box",
        "clearance_bottle",
    ):
        check_exports(EVIDENCE / d)
    summary = check_exports(trial_dir)
    meta = json.loads((trial_dir / "manifest.json").read_text(encoding="utf8"))
    train = json.loads((train_dir / "manifest.json").read_text(encoding="utf8"))
    dev = json.loads(
        (EVIDENCE / "development" / "manifest.json").read_text(encoding="utf8")
    )
    forest = json.loads((MODELS / "forest.json").read_text(encoding="utf8"))
    previous = {c["seed"] for m in (train, dev) for c in m["cases"]}
    previous.update(forest["training_seeds"] + [forest["validation_seed"]])
    if any(meta["training_seed_overlap"].values()) or previous & {
        c["seed"] for c in meta["cases"]
    }:
        raise ValueError("Benchmark seed also used for training")
    for policy, file in (("ml", "forest.json"), ("rl", "q.json")):
        if digest(MODELS / file) != meta["model_sha256"][policy]:
            raise ValueError(f"{file} differs from evaluated model")
    count = reproduce_q(
        train_dir, json.loads((MODELS / "q.json").read_text(encoding="utf8"))
    )
    print(f"Q-table matches all {count} logged updates after replay")
    for row in summary:
        if row["layout"] == "tasks":
            print(f"{row['policy']}: {row['successes']}/{row['n']} tasks passed")
    print(
        "Checked saved runs only. To rerun the simulation, use python -m v4 benchmark --randomize."
    )


def check_exports(directory):
    """Rebuild every table in memory. Compare headers, values and row order."""
    rows, meta = read_run(directory)
    summary = list(summaries(rows))
    for filename, table in tables(rows, meta, summary):
        path = directory / filename
        with path.open(encoding="utf8", newline="") as stream:
            actual = list(csv.reader(stream))
        keys = list(table[0])
        expected = [keys] + [
            ["" if r[k] is None else str(r[k]) for k in keys] for r in table
        ]
        if actual != expected:
            raise ValueError(f"Table differs from episode log: {path}")
    return summary


if __name__ == "__main__":
    try:
        main()
    except (ValueError, OSError, KeyError) as exc:
        raise SystemExit(f"Verification failed: {exc}") from exc
