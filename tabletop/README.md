# Controller guide

Pick and place cups, bottles and boxes with a Franka Panda in PyBullet. Each trial uses YOLO and depth data to locate the target, checks the grasp and carry path, then tracks contact forces during execution.

[Quick start](#run-from-the-repository-root) · [Experiment results](../results/README.md) · [Notebook](../Tabletop_Robot.ipynb) · [Per-condition results](../results/benchmark/paired.csv)

| Camera detection | Side grasp | Lift | Released bottle |
| --- | --- | --- | --- |
| ![Detected bottle and two other objects](../results/demo/images/1076_1_bottle_multi_ml/01_detect.png) | ![Two fingers close around the bottle](../results/demo/images/1076_1_bottle_multi_ml/grip_1.png) | ![Lifted bottle](../results/demo/images/1076_1_bottle_multi_ml/lifted_1.png) | ![Bottle after placement](../results/demo/images/1076_1_bottle_multi_ml/final.png) |

The four images show one saved ML demo with seed 1076. The independent benchmark uses other seeds.

## Run from the repository root

Run these commands from the repository root. We tested on Linux with Python 3.11, PyBullet DIRECT and CPU inference.

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r tabletop/requirements.txt
python -m tabletop.verify
python -m tabletop demo --images
```

Open [the notebook](../Tabletop_Robot.ipynb) for Colab or local Jupyter. For Colab, upload the full submission ZIP when prompted. Earlier macOS environments had problems initializing YOLO. Use Linux if inference crashes.

Add `--gif` to record a demo and `--trial N` to select the Nth draw for a seed, starting at 1. To repeat the bottle clearance check with a replay, run

```bash
python -m tabletop demo --object bottle --layout multi --policy rl --seed 5106 --trial 1 --randomize --hand-clearance-mm 3 --gif
```

The extra clearance applies to non-finger links near the target during planning. It defaults to zero. Larger values can rule out feasible grasps. The runtime contact checks stay active.

The demo loads `models/best.pt` by default. Use `--weights PATH` on simulation commands for another trusted detector. The default policy reads the supplied forest, so running a demo needs no training. Every new run writes into a fresh folder under `outputs/v4/` unless `--out` specifies a new location.

### Choose a demo

```bash
python -m tabletop demo --object cup --layout single --policy geometry --images
python -m tabletop demo --object bottle --layout multi --policy ml --seed 1076 --images
python -m tabletop demo --object box --layout blocked --policy ml --images
python -m tabletop demo --object box --layout control --policy geometry
python -m tabletop demo --object bottle --layout single --policy rl --images
python -m tabletop.detour
python -m tabletop.detour --iterations 0
```

The control forbids pushing and should stop when the approach gap is too small. The last two commands are a matched, purpose-built cup transfer with a fixed sphere obstructing the carried object. They write their own `fixture.json` and frames. Running the two commands together lets you inspect what changes when the detour planner is disabled. The geometry of this test obstacle is known to the planner.

## What the robot does

1. **Observe.** Detect the requested class and the expected distractors. Use depth and camera geometry to estimate tabletop coordinates. Reacquire once if an object is missing. An overlap score from simulator labels contributes only to final evaluation.
2. **Select an admissible action.** The same clearance rule applies to all policies. For the adaptive box task the guard can require one push when the estimated gap is below 18 mm or direct modes are exhausted. A push needs physical contact, at least 40 mm of projected displacement and at least 35 mm of displacement in a new visual estimate. The controller then plans the grasp again.
3. **Screen candidate grasps.** Check inverse kinematics, limits, interpolated edges, shared jaw closure and the remaining route before moving to the grasp. The route includes approach, alignment, grasp, bottle test lift, lift, carry, placement, opening and retreat. Planning restores each temporary Bullet state. During execution, measurements after closure and before carrying or placing replace the predicted tool-to-object transform.
4. **Choose a pose.** Rank up to three feasible candidates in a mode. The weighted score uses opposed contact geometry (30%), obstacle clearance (25%), downstream joint margin (20%), shorter joint travel (15%) and height alignment (10%). These are design weights. Default searches consider 25 top poses and up to 42 initial side poses. Buffered screening adds 24 intermediate bottle angles and heights if that side search finds no solution.
5. **Move with feedback.** Only the two jaw joints are coupled. The object remains free under gravity and contact friction after activation. Bottles receive a 20 mm test lift before a 75 mm lift. Require both fingers, at least 0.25 N per finger for bottles, a weaker-to-stronger force ratio of at least 0.12 for bottles and tool-relative translation within 14 mm. Grip feedback runs every ten physics steps, with three consecutive misses or a failed strict waypoint check triggering a stop. Forbidden contacts are monitored on each physics step.
6. **Retry or stop.** A closure or short test-lift failure can trigger a guarded return, release near the table, re-observation and selection of a different pose in the same scene. The default permits one such recovery. No physical retry follows a forbidden contact or a failure during full transport. Trying another mode while still planning does not use the physical retry budget.
7. **Verify.** A success requires the correct detection (IoU at least 0.50), verified push if used, lift, transport, release, table support and planar error below 40 mm, with no forbidden contacts. The target position is (0.70, 0.10) metres. A completed log may report an unsuccessful task.

### How the policies differ

| Policy | How it prioritizes actions | Model |
| --- | --- | --- |
| `geometry` | Try top, then side if permitted | Fixed order, shared V4 planner |
| `ml` | Rank available actions by predicted success using class, obstacle count, confidence, estimated gap and proposed action | [48-tree random forest](../models/forest.json) |
| `rl` | Select the largest allowed Q-value using object, obstacle count, gap bin, push/retry history and available actions | [Tabular Q-learning](../models/q.json) |

Only allowed actions reach a policy. In a push-only state the guard determines the action. The learning problem mainly concerns grasp order, failed planning and recovery. Both learned policies work at the task level. Inference leaves the supplied parameters unchanged. An unseen Q entry starts at zero and ties follow the allowed order.

The Q update uses learning rate 0.35 and discount 0.92. Training tries unvisited actions, then uses an epsilon schedule from 0.35 to 0.05 and six shuffled replay passes by default. A completed grasp earns +1 minus a bounded search cost. A nonterminal rejected mode costs 0.15, a verified push costs 0.08 and an eligible recovery costs 0.30. A terminal failure costs 1, or 1.5 on forbidden contact. The recorded Q table can be reconstructed from the saved transitions with `python -m tabletop.verify`.

## Experiments and training

```bash
# Small paired check
python -m tabletop benchmark --randomize --seeds 5101 --objects bottle --layouts multi
# Reproduce the 162-row evaluation
python -m tabletop benchmark --randomize --out outputs/v4_benchmark
# Expand to 10 draws per seed and class
python -m tabletop benchmark --randomize --seeds 6101 6102 6103 --trials 10 --out outputs/v4_large
# Refitting leaves the shipped models untouched
python -m tabletop train-ml --out outputs/refit_forest.json
python -m tabletop train-rl --randomize --screening initial --out outputs/rl_training
python -m tabletop demo --policy rl --model outputs/rl_training/q.json
python -m tabletop demo --policy ml --model outputs/refit_forest.json
python -m tabletop summarize results/benchmark
```

Use `--screening initial` for the historical training and development protocol. The current default uses the larger table buffer and extra bottle grid. A new RL training run with that default can produce different Q values. Supplying `--model` to RL training continues a previous table. `--replay`, `--learning-seed`, `--pool`, `--side-budget`, `--retries` and `--rrt-iterations` are tunable. Use `python -m tabletop benchmark --help` for selectors.

For parallel runs, start separate processes with disjoint seeds and new output directories. Join them with `python -m tabletop combine outputs/shard1 outputs/shard2 --out outputs/merged`. The merger checks complete matching, model hashes, dependencies, settings, package versions and duplicate rows. All runs use the same scenario definitions for every policy. Avoid combining training runs or reusing evaluation seeds for tuning.

### Output files

| File | Purpose |
| --- | --- |
| `manifest.json` | Settings, model hashes, dependency fingerprints, package versions and exact initial conditions |
| `episodes.jsonl` | Flushed per-episode decisions, score components, rejections, stage checks, transitions and errors |
| `trials.csv` | Flat records, selected actions, push flags, recovery counts, errors in metres and elapsed seconds |
| `summary.csv` | Counts per policy and layout, including a separate non-control task total |
| `paired.csv` | One row per matched condition when multiple policies run |
| `images/` | Detection, grip, lift and final frames when enabled |
| `q.json` | Learned table for a training run |

### Tests and code map

```bash
python -m pytest -q tests
V4_PHYSICS=1 python -m pytest -q tests archive
```

| Files | Responsibilities |
| --- | --- |
| [config](config.py), [CLI](__main__.py) | Scene draws, limits, guard values and commands |
| [scene](scene.py), [vision](vision.py) | Scene setup, camera rendering, detection and projection |
| [candidates](candidates.py), [kinematics](kinematics.py) | Candidate poses, IK, push screening |
| [world](world.py), [grip](grip.py) | Simulator lifecycle, perception, motor control, contact preview and slip feedback |
| [planning](planning.py), [RRT*](rrtstar.py) | Kinematic preflight, attached-shape prediction during planning only, joint-space detours |
| [execution](execution.py), [episode](episode.py) | Stage checks, guarded recovery, termination and rewards |
| [policy](policy.py), [learning](learn.py) | Forest export and inference, option masks, online Q updates and exploration |
| [experiments](experiments.py), [records](records.py), [verification](verify.py) | Batch runs, summaries, integrity checks and transition replay |
| [detour](detour.py), [tests](../tests/) | Controlled transfer and automated checks |

### Interpretation limits

The detector supplies RGB-D estimates. The planner also uses known collision geometry and simulator poses, and the contact monitors use simulator state. The main benchmark uses static obstacles. A separate moving-sphere fixture checks interruption during transport. Collision screening samples joint edges at up to 0.035 radians per joint. The default table buffer is 6 mm for checked non-finger links and 1 mm for fingers. The planner samples a carried rigid shape and checks obstacle clearance at 1 mm. The push primitive uses the existing V2 approach and stroke checks, followed by a new visual observation. RRT* operates only on blocked carry edges with finite search and checked shortcuts. Continuous collision freedom, exhaustive self-collision detection, global optimality, hardware performance and real-world safety have not been established.

