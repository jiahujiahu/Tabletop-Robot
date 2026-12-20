# Tabletop Robot

A Franka Panda picks up cups, bottles and boxes in PyBullet. When another object blocks the gripper, the arm can push the target into open space, look again and plan a grasp.

![The Panda pushes a box away from a bottle, then grasps and places it](demos/push.gif)

[Run the notebook](Tabletop_Robot.ipynb) · [Watch all four demos](demos/README.md) · [Read the experiments](docs/experiments.md) · [Controller guide](tabletop/README.md)

## Run one scene

We tested on Linux with Python 3.11 and CPU inference. The simulation runs headless. The detector and both trained action policies are included.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
make demo
```

Open `replay.gif` under the printed run folder. The yellow circle marks the placement tolerance. The default demo picks up a bottle. To run the box scene shown above, use `python -m tabletop demo --object box --layout blocked --gif`. No Make installation is needed for the Python commands.

Each run writes to a fresh folder under `outputs/`. Check `trials.csv` for outcomes and `episodes.jsonl` for observations, rejected candidates and contact events. A completed run can contain failed tasks.

## What changed the outcome?

The three policies placed the same 94 objects in 96 matched tasks on 12 new seeds. The forest checked 37% fewer grasp candidates than the fixed-order policy. Both failures involved the same box pose. [The two follow-up tests](docs/experiments.md#the-box-on-seed-6108) show why the height of a tilted box matters.

| Action selection | Original run | New scenes | Mean candidates on new scenes | Mean XY error on successful placements |
| --- | ---: | ---: | ---: | ---: |
| Top first, then side | 47/48 | 94/96 | 16.75 | 0.64 mm |
| Random forest | 48/48 | 94/96 | 10.50 | 0.64 mm |
| Tabular Q-learning | 46/48 | 94/96 | 15.57 | 0.68 mm |

The original run used six seeds. The new run used different seeds and 3 mm of clearance between the target and non-finger links. Compare policies within each column. The runs cannot isolate the benefit of a code change.

[Original results](results/README.md) · [New paired outcomes](results/holdout/paired.csv) · [Ablations](results/summary/switches.csv) · [Planner comparison](results/summary/planners.csv)

## How a trial works

```mermaid
flowchart TD
    A["YOLO and depth"] --> B{"Is there space to grasp?"}
    B -->|"Blocked box, push allowed"| C["Push once and verify displacement"]
    C --> A
    B -->|"Clear"| D["Rank top and side approaches"]
    D --> E["Check grasp, lift, carry and release"]
    E --> F["Execute with force and slip checks"]
    F -->|"Early failure, retry available"| G["Release and withdraw"]
    G --> A
    F -->|"Placed"| H["Check support and position"]
    F -->|"Forbidden contact"| I["Stop"]
```

The robot checks a sampled joint path with a model of the carried object. It measures the grip again after closing the fingers. If a carry edge is blocked, it can search for a detour with RRT*. The simulator supplies collision geometry and contact data. Results apply to these simulated scenes.

## Reproduce the work

```bash
make check     # Audit saved results and replay Q updates
make test      # Run the fast tests
make physics   # Include motor, contact and recovery tests
make figures   # Rebuild CSV tables and plots
```

For a new benchmark use `python -m studies.run holdout --out outputs/holdout`. It runs 288 physical simulations and can take a while. [The experiment guide](docs/experiments.md) gives the smaller comparisons and exact settings.

| Path | Start here for |
| --- | --- |
| [tabletop](tabletop/episode.py) | One trial, from detection to placement |
| [configs](configs/) | Hand clearance, noise, grasp selection and tilt compensation |
| [models](models/) and [data](data/) | Detector, exported policies and forest training rows |
| [studies](studies/run.py) | Matched experiments, training and statistics |
| [tests](tests/) | Regression and simulation tests |
| [results](results/) | Manifests, trial logs, summaries and plots |
| [archive](archive/README.md) | Earlier notebooks, code and experiments |
| [v4](v4/) | Compatibility for the previous CLI commands |

## Project notes

MIE1075 team project. See the [proposal](docs/Project%20Proposal.pdf), [contributors](https://github.com/jiahujiahu/Tabletop-Robot/graphs/contributors) and [model provenance](results/README.md#model-provenance).

The system uses [PyBullet](https://github.com/bulletphysics/bullet3), [Ultralytics YOLO](https://github.com/ultralytics/ultralytics) and [scikit-learn](https://scikit-learn.org/). Planning and action selection build on [Karaman and Frazzoli, 2011](https://doi.org/10.1177/0278364911406761) and [Watkins and Dayan, 1992](https://doi.org/10.1007/BF00992698).
