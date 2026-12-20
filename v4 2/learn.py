"""Train a pre-action outcome model on matched, logged V3 trials. No simulator needed."""

import csv
import json
from pathlib import Path

import numpy as np

from .policy import FEATURES, Forest, State


def observations(root):
    # Auto rows repeat top-only successes. Keep only side fallbacks from multi_auto
    # where the data contain no multi_side control. Do not label an unexecuted push.
    seen = set()
    for path in sorted(Path(root).glob("expanded_*.csv")):
        with path.open(newline="", encoding="utf8") as f:
            for row in csv.DictReader(f):
                if row["algorithm_version"] != "adaptive_v3" or row["success"] not in (
                    "True",
                    "False",
                ):
                    raise ValueError(f"Bad V3 record in {path}")
                variant = row["variant"]
                if variant in {"single_top", "single_side", "multi_top"}:
                    action = variant.split("_")[1]
                elif (
                    variant == "multi_auto"
                    and row["grasp_mode"] == "side"
                    and row["fallback_used"] == "True"
                ):
                    action = "side"
                elif (
                    variant == "adaptive_blocked"
                    and row["decision"] == "push"
                    and row["push_contact"] == "True"
                ):
                    action = "push"
                elif variant == "adaptive_clear" and row["decision"] == "grasp":
                    action = row["grasp_mode"]
                else:
                    continue
                k = (int(row["seed"]), int(row["trial"]), row["object"], variant)
                if k in seen:
                    raise ValueError(f"Duplicate training key {k}")
                seen.add(k)
                count = (
                    0
                    if variant.startswith("single")
                    else 2
                    if variant.startswith("multi")
                    else 1
                )
                gap = float(row["clearance_before_m"] or "inf")
                if not row["confidence"] or (count and not np.isfinite(gap)):
                    continue
                state = State(row["object"], count, float(row["confidence"]), gap)
                yield k[0], state, action, int(row["success"] == "True")


def train(root, holdout, seed=1075):
    from sklearn.ensemble import RandomForestClassifier

    rows = list(observations(root))
    train_rows = [x for x in rows if x[0] != holdout]
    valid = [x for x in rows if x[0] == holdout]
    if not valid or len({r[-1] for r in train_rows}) < 2:
        raise ValueError("Need expanded V3 CSVs and disjoint training/validation seeds")
    X = np.stack([s.features(a) for _, s, a, _ in train_rows])
    y = np.array([v for *_, v in train_rows])
    clf = RandomForestClassifier(
        n_estimators=48, max_depth=6, min_samples_leaf=2, random_state=seed, n_jobs=1
    )
    clf.fit(X, y)
    trees = []
    for est in clf.estimators_:
        t = est.tree_
        trees.append(
            [
                [
                    int(t.feature[i]),
                    float(t.threshold[i]),
                    int(t.children_left[i]),
                    int(t.children_right[i]),
                    float(t.value[i, 0, 1] / t.value[i, 0].sum()),
                ]
                for i in range(t.node_count)
            ]
        )
    data = dict(
        format="v4-rf-1",
        features=list(FEATURES),
        trees=trees,
        seed=seed,
        training_seeds=sorted({x[0] for x in train_rows}),
        training_rows=len(train_rows),
        validation_seed=holdout,
        validation_rows=len(valid),
    )
    forest = Forest(data)
    expected = clf.predict_proba(np.stack([s.features(a) for _, s, a, _ in rows]))[:, 1]
    actual = np.array([forest.probability(s, a) for _, s, a, _ in rows])
    np.testing.assert_allclose(actual, expected, atol=1e-10)
    scores = np.array([forest.probability(s, a) for _, s, a, _ in valid])
    truth = np.array([r[3] for r in valid])
    data["validation_accuracy"] = float(((scores >= 0.5) == truth).mean())
    data["validation_brier"] = float(np.mean((scores - truth) ** 2))
    return data


def save(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8") as out:
        json.dump(obj, out, allow_nan=False, sort_keys=True, separators=(",", ":"))
        out.write("\n")
