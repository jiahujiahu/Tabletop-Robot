"""Compare early and final Q checkpoints on the same eight held-out scenes."""

import argparse
from pathlib import Path

import numpy as np

from tabletop.config import ROOT, cases
from tabletop.experiments import batch
from tabletop.learn import save
from tabletop.policy import QTable
from tabletop.records import read_run
from tabletop.verify import reproduce_q

from .run import BASE, LEARNING_SEEDS


def checkpoint(source, episodes=8):
    import json

    rows, meta = read_run(source)
    model = json.loads((source / "q.json").read_text())
    reproduce_q(source, model)
    if not 0 < episodes < len(rows):
        raise ValueError("Expected a proper training prefix")
    prefix = rows[:episodes]
    updates = [t for r in prefix for t in r["transitions"]]
    table = QTable(alpha=model["alpha"], gamma=model["gamma"])

    def update(t):
        table.update(
            t["state"], t["action"], t["reward"], t["next_state"], t["next_actions"]
        )

    for t in updates:
        update(t)
    # Use the same replay budget at both checkpoints. Replay never consumes
    # transitions beyond the selected prefix.
    rng = np.random.default_rng(meta["seed"] + 123)
    for _ in range(model["replay_passes"]):
        for i in rng.permutation(len(updates)):
            update(updates[i])
    return dict(
        **table.export(),
        episodes=episodes,
        training_seeds=sorted({r["seed"] for r in prefix}),
        new_transitions=len(updates),
        seed=meta["seed"],
        replay_passes=model["replay_passes"],
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, choices=LEARNING_SEEDS, required=True)
    p.add_argument("--source", type=Path, default=ROOT / "results/q_repeats")
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    q = checkpoint(args.source / str(args.seed) / "train")
    args.out.mkdir(parents=True, exist_ok=False)
    save(args.out / "q.json", q)
    scenes = cases(
        [3401], 1, layouts=["single", "multi", "clear", "blocked"], randomized=True
    )
    batch(args.out / "test", scenes, BASE, ["rl"], model_file=args.out / "q.json")


if __name__ == "__main__":
    main()
