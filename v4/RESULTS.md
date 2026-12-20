# V4 simulation results

## Final paired evaluation (4.0.0)

We tested the frozen controllers on seeds **5101–5106**, with one draw per class and seed. Each policy saw the same 48 task conditions and six additional direct-only controls. The dataset has **162 records** across three policies. Reusing poses across layouts and across controllers creates matched comparisons. It does not give 162 independent trials.

| V4 action policy | First grasp succeeded | Success after recovery | Completed | Cups | Bottles | Boxes | Mean XY error on successes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Geometry | 47 | 0 | 47/48 (97.92%) | 12/12 | 11/12 | 24/24 | 0.39 mm |
| Random forest | 47 | 1 | 48/48 (100%) | 12/12 | 12/12 | 24/24 | 0.46 mm |
| Q-learning | 46 | 0 | 46/48 (95.83%) | 12/12 | 11/12 | 23/24 | 0.55 mm |

Each seed generates single and multi-object tasks for the cup, bottle and box, plus clear and blocked box tasks. All three policies completed all six blocked tasks with a verified push. The direct-only control uses the corresponding blocked layout but disables pushing. All 18 control records stopped at the clearance guard without a grasp attempt. Controls are excluded from the task denominator.

The forest finished one more condition than the fixed-order V4 policy. These six seeds are too few to establish a general advantage. The controllers share the same V4 execution code. This comparison cannot measure a gain over V3 or isolate a causal effect of the bottle modifications.

[Summary](evidence/benchmark/summary.csv) · [Paired rows](evidence/benchmark/paired.csv) · [All trials](evidence/benchmark/trials.csv) · [Event logs](evidence/benchmark/episodes.jsonl) · [Configuration](evidence/benchmark/manifest.json)

### What went wrong and what recovered

- **5106, bottle, multi-object.** Each controller initially selected `side-192`. After closure, the measured transform invalidated the predicted carry path. The arm released the supported bottle, withdrew and observed it again. The forest picked `side-28` and finished 4.11 mm from the target. The other two policies selected `top-1` and stopped when link 8 triggered the target contact guard. This is the forest's one successful physical retry.
- **5104, box, single-object.** Q-learning selected a side approach. The link 8 contact guard stopped the attempt. The other controllers chose a top grasp and finished.
- The final task runs recorded zero obstacle or robot-table contact flags. Three records triggered the arm-to-target guard described above. A guard event can be raised from a Bullet contact manifold before a visible penetration. No such event is credited as a success.

Reproduce the recovery on the supplied model with `python -m v4 demo --object bottle --layout multi --policy ml --randomize --seed 5106 --images`. The randomized flag matters.

## Dedicated RRT* transfer

| Frame | Start | Carry waypoint 1 | Carry waypoint 2 | Release |
| --- | --- | --- | --- | --- |
| Cup with fixed spherical obstacle | ![Start](evidence/detour/01_detect.png) | ![Detour](evidence/detour/carry_1.png) | ![Destination](evidence/detour/carry_2.png) | ![Release](evidence/detour/final.png) |

A fixed 14 mm radius sphere lies in the swept volume of a lifted cup. Its coordinates are known to the planner. The first candidate passed with a detour. The carry-stage search collected 125 nodes and made two rewires. The first feasible joint-space cost was 1.422 radians. The final route after search and shortcutting had cost 1.256 radians. The controller executed two edges, released the cup and finished 0.395 mm from the planar goal.

With detours disabled, the planner tested nine candidates, selected a different grasp and completed a one-edge transfer with 0.256 mm error. Both tasks succeeded. No detour was executed in the 144 ordinary final task records. This dedicated test demonstrates that the planner can execute a bypass when the chosen grasp needs one. The test does not establish a success-rate improvement.

[Detour trace](evidence/detour/fixture.json) · [Direct trace](evidence/direct/fixture.json) · [Test code](tests/test_physics.py)

## Model provenance

| Step | Inputs | Observed outcome |
| --- | --- | --- |
| Forest fitting | 72 usable V3 action records, seeds 1077–1078 | 48 trees trained on observed action outcomes |
| Forest validation | 36 action records, seed 1079 | 31/36 correct at threshold 0.5, Brier score 0.1162 |
| RL fitting | 48 motor-driven episodes, seeds 3201–3206, initial screening | 61 state transitions, six shuffled replay passes, 44 completed training episodes |
| V4 development | Seeds 4101–4106, initial screening | Geometry 46/48, forest 46/48, Q-learning 43/48 |
| V4 evaluation | Seeds 5101–5106, buffered screening | See the final paired table above |

The forest predicts the outcome of a proposed action. Its validation accuracy concerns V3 records. It is distinct from V4 end-to-end task success. Training excludes repeated automatic top successes, direct-only rejections and unexecuted pushes. Side fallback and push outcomes remain conditional on earlier decisions. Neither model learns from the final evaluation outcomes. The original inputs for fitting the forest are the six `expanded_*.csv` files under `evaluation/adaptive_manipulation_v3/`.

The RL table contains high-level action values learned during actual PyBullet trials. Training includes failed planning, verified pushes, successful placements and failed executions. Decisions use permitted actions only. The policy has coarse state bins, a small training set and limited evidence for rare recoveries. Q-learning did not outperform the two other policies on these evaluation conditions.

[Forest](models/forest.json) · [Q table](models/q.json) · [Training records](evidence/training/episodes.jsonl) · [Training totals](evidence/training/summary.csv)

## Why the screening profile changed

During development three Q-policy side grasps triggered the table guard. In the buffered profile, checked non-finger links need 6 mm of table clearance and fingers retain 1 mm. The bottle planner can also try 24 additional side poses after exhausting its primary grid. Models stayed frozen. The earlier development and training manifests predate the profile field. They correspond to `--screening initial`.

We reran the three affected box cases before the final benchmark. All three finished without triggering the table guard. We also reran the two unsolved development bottle layouts with the forest. Both remained unsolved at the planning stage. These five checks were selected because they had failed. They must stay separate from the final evaluation.

[Original development rows](evidence/development/paired.csv) · [Box rechecks](evidence/recheck_boxes/trials.csv) · [Bottle rechecks](evidence/recheck_bottles/trials.csv)

## Reproduction notes

All evidence uses a simulated Panda with known shapes, RGB-D localization, a fixed detection checkpoint and motor-driven contact physics. Randomization varies target mass from 75 to 140 g, target lateral friction from 0.35 to 0.85 and the adaptive box-to-obstacle center offset from 76 to 85 mm when blocked or 150 to 205 mm when clear. Initial position, camera and ordinary yaw come from the seed. Adaptive boxes use yaw zero.

The baseline files correspond to [Tabletop-Robot commit afb309f](https://github.com/jiahujiahu/Tabletop-Robot/tree/afb309fda8976216c269c5a79dbe92992b9315e7). The manifest records runtime versions and SHA-256 hashes. The measured runs used Linux, Python 3.11.18, NumPy 2.4.6, PyBullet 3.2.7, Torch 2.14.1+cpu, Ultralytics 8.4.224 and Pillow 13.0.0. Scikit-learn 1.9.1 fitted the forest. Package versions, device choice and floating-point differences can affect replay. Benchmark shards ran concurrently, so wall times are diagnostic only.

For version 4.0.0, the combined validation command `V4_PHYSICS=1 python -m pytest -q v4/tests test_mie1075_adaptive_v3.py` passed **44 tests** locally. These comprise 20 algorithm and evidence checks, 11 V4 physics tests and 13 existing V3 tests. Two recovery tests intentionally inject a closure rejection. The independent benchmark does not inject failures. The supplied notebook's default cells ran in a local in-process Jupyter kernel. Google Colab and a physical robot have not been tested with this release.

## Hand clearance checks

In version 4.1.0 we revisited two scenes where the palm had contacted the target. We added 3 mm of clearance between the target and non-finger links during path checks. The Q controller placed the box on its first attempt. All three controllers placed the bottle after a retry. The forest had already solved that bottle scene in the original benchmark.

These four runs used known cases. They show that a small margin can help in these scenes. Estimating a new success rate would require fresh test seeds.

```bash
python -m v4 benchmark --objects box --layouts single --policies rl --seeds 5104 --randomize --hand-clearance-mm 3
python -m v4 benchmark --objects bottle --layouts multi --policies ml geometry rl --seeds 5106 --randomize --hand-clearance-mm 3
```

[Box trial](evidence/clearance_box/trials.csv) · [Bottle trials](evidence/clearance_bottle/trials.csv)
