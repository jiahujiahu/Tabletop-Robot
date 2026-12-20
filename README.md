# Tabletop Robot

A simulated Franka Panda picks up cups, bottles and boxes and places them inside a target circle. YOLO identifies the object, depth gives its position, and the planner checks whether the arm can reach, lift and carry it. When a box blocks the grasp, the robot can push it, look again and replan.

## Run a bottle pickup

Use Python 3.11 on Linux. The simulation runs headless on CPU. The detector weights and both learned policies are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r v4/requirements.txt
python -m v4.verify
python -m v4 demo --gif --out outputs/bottle
```

Open `outputs/bottle/images/1076_1_bottle_multi_ml/replay.gif` to watch the run. The yellow circle marks the placement tolerance. The replay samples the executed motion and speeds it up. For the measured error and contact history, read `trials.csv` and `episodes.jsonl` in the run folder. Each run needs a fresh output directory. Omit `--out` to generate one automatically.

For the [notebook](v4/MIE1075_V4.ipynb) and earlier analysis scripts, install `requirements.txt` from the project root. For Colab, open the notebook and upload the full submission ZIP when prompted.

## Where to start

- [Controller and experiments](v4/README.md) explains the grasp score, recovery rules, RRT* and training commands.
- [Results](v4/RESULTS.md) compares geometry, random forest and Q-learning on the same scenes.
- [Episode loop](v4/episode.py) connects perception, action selection, planning and motor control.
- [Tests](v4/tests/) cover planning, recorded evidence and simulated contact. The root-level Python files include the shared simulator and earlier experiments.

## Checks

Run these from the project root after installing `requirements.txt`.

```bash
python -m pytest -q
V4_PHYSICS=1 python -m pytest -q
```

The first command skips the opt-in physics module. The second runs the full suite, including a blocked grasp, a carry detour and a recorded bottle pickup. Verification checks the bundled data and replays the Q updates. To generate new measurements, use `python -m v4 benchmark --randomize`.

The saved benchmark used version 4.0.0. Version 4.1.0 adds an optional hand clearance margin, replay and stricter consistency checks. The [clearance checks](v4/RESULTS.md#hand-clearance-checks) revisit selected cases and are excluded from the benchmark. All results are from PyBullet.
