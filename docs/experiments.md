# Evaluation

All runs use a simulated Franka Panda. The detector estimates object positions from RGB and depth. The planner also has access to simulator collision geometry and measured poses. The policy ranks actions that pass the guard. A blocked box can leave pushing as the only admissible action.

## Twelve new scene seeds

[Paired results](../results/holdout/paired.csv) · [Trial logs](../results/holdout/episodes.jsonl) · [Settings](../results/holdout/manifest.json) · [Statistics](../results/summary/holdout.csv)

Seeds 6101–6112 each produce eight tasks. Each of the three classes appears alone and with two distractors. Two additional box layouts have either a clear or a blocked approach. Each policy starts from the same poses, camera draw, target mass, friction and obstacle placement. All three use a 3 mm planning margin for non-finger links near the target.

![The forest examined fewer candidates at the same placement rate](../results/summary/holdout.png)

The forest checked 10.50 candidates per task against 16.75 for geometry and 15.57 for tabular Q-learning. The 37.3% reduction relative to geometry is a count of candidate checks. Concurrent workers and different machine loads make elapsed times unsuitable for a speedup claim. All 36 blocked trials included a verified push.

Each policy succeeded on the same 94 of 96 tasks. Each completed all eight tasks on 11 of the 12 seeds. A 95% Wilson interval for the fraction of **seeds with all eight tasks completed** is 64.6% to 98.5%. This wider interval reflects how few independently drawn scenes we have. The [paired comparisons](../results/summary/paired.csv) show zero wins and zero losses against geometry. The exact two-sided sign-flip calculation treats the seed as a block. A tie provides no evidence of a placement advantage.

The [original benchmark](../results/README.md) used seeds 5101–5106 and a zero extra hand margin. The new run used the frozen 4.1 controller at [7e83832](https://github.com/jiahujiahu/Tabletop-Robot/tree/7e8383212acd23f1f232194696a11ce130e52f53) before the package move. Each record retains its original manifest. The following command runs the matching protocol with the current controller.

```bash
python -m studies.run holdout --out outputs/holdout
```

## The box on seed 6108

The box was lifted in both layouts. All policies stopped during path revalidation. In the single-object layout the predicted place edge failed. In the multi-object layout the predicted release height was outside the allowed range. Neither failure triggered an obstacle contact flag.

A tilted corner can reach the table before a horizontal box would. The optional [tilt profile](../configs/tilt.yaml) predicts the box orientation at release from the measured gripper transform. It measures the vertical extent in a temporary simulation state and restores that state before execution. The final release-height and collision checks still run.

With the current code and compensation off, the forest reproduced both failures. With compensation on, the forest placed both boxes in the [targeted follow-up](../results/tilt/trials.csv), with 2.01 mm and 3.33 mm of XY error. These scenes were selected after inspection. The original 94/96 score stands. Compare the [matched control](../results/tilt_control/trials.csv) with the follow-up.

```bash
python -m tabletop benchmark --objects box --layouts single multi --policies ml --seeds 6108 --randomize --config configs/buffered.yaml --out outputs/control
python -m tabletop benchmark --objects box --layouts single multi --policies ml --seeds 6108 --randomize --config configs/tilt.yaml --out outputs/tilt
```

## Ablations and robustness

The forest ran on four bottle scenes with distractors and four blocked boxes, drawn from seeds 6201–6204. We changed one option at a time. Each comparison uses the corresponding subset of the full run. Counts across these variants share scenes.

![Placement rates for the full system and each change](../results/summary/switches.png)

| Change | Result | Interpretation |
| --- | ---: | --- |
| Full controller | 8/8 | Seven first attempts and one successful retry |
| No retry | 7/8 | The measured grip on bottle 6204 invalidated the place path |
| First feasible pose | 8/8 | Same search budget, different selection rule |
| No bottle test lift | 4/4 | Bottle scenes only. Other contact checks stay active |
| No extra hand margin | 8/8 | No observed difference on this subset |
| No pushing | 0/4 | All blocked boxes stopped at the clearance guard before any grasp |
| Direct carry only | 8/8 | These scenes did not require a detour |
| Noisy RGB-D | 8/8 | Gaussian standard deviations of 12 intensity levels and 4 mm depth |
| Different dimensions | 8/8 | Bottle radius increased 10%. One box half-width decreased 28% |

The shape test keeps nominal dimensions in the perception model and uses the changed collision shapes in PyBullet. The camera test perturbs depth in metres before conversion back to a depth buffer. Both tests have a small sample and known classes. Neither establishes robustness to unseen object categories.

[All comparisons](../results/summary/switches.csv) · [Raw records](../results/ablation/)

```bash
python -m studies.run ablation --out outputs/ablation
python -m studies.run ablation --only no_recovery --out outputs/retry_check
```

## Carry planning

A sphere obstructs the swept volume of the cup. The planner knows the sphere location. For each radius we ran direct interpolation, RRT, RRT* and RRT* with a final shortcut pass. The search budget is 160 iterations. RRT takes the first solution. RRT* can rewire the tree and continue improving its route.

![Joint travel for three obstacle radii](../results/summary/planners.png)

The direct controller placed the cup in two of three runs. All three tree methods completed all three runs. None of these 12 trials raised a forbidden contact flag. The direct controller sometimes chose another grasp, so these are complete task comparisons with potentially different carry endpoints. The shortcut pass changed little in these fixtures. No detour was executed in the 288 ordinary holdout runs.

The [moving obstacle test](../results/planning/moving/fixture.json) moved a simulated sphere across the carry lane. The proximity guard stopped motion at carry tick 652 within a 15 mm threshold. This is an interruption test. The system does not predict a moving obstacle's trajectory or resume the transfer.

[Costs, candidate counts, search time and contacts](../results/summary/planners.csv)

```bash
python -m studies.run planning --out outputs/planning
python -m tabletop.detour --moving --gif
```

## Learning

The original table was trained for 48 episodes. The [training log](../results/training/episodes.jsonl) contains 61 updates before shuffled replay. Unavailable actions are masked for every policy.

![Learned values for the original policy](../results/summary/q_values.png)

For a separate repeatability check we trained three new tables on the same 16 tasks from scene seeds 3301 and 3302. Exploration seeds 11, 29 and 47 each produced 14 successful training episodes. The eight fixed evaluation tasks on seed 3401 produced 8, 7 and 6 successes respectively. The earlier eight-episode checkpoints scored 8/8, 7/8 and 6/8 as well. The same test scenes are reused. These counts describe sensitivity to action selection during training.

![Rolling return, placement rate and exploration schedule](../results/summary/learning.png)

[Learning results](../results/summary/learning.csv) · [Checkpoints and traces](../results/q_repeats/)

```bash
python -m studies.run q --out outputs/q_repeats
for seed in 11 29 47; do
  python -m studies.prefix --seed "$seed" --source outputs/q_repeats --out "outputs/q_repeats/$seed/early"
done
```

The early checkpoint uses the first eight logged episodes of the same exploration schedule. Both checkpoints receive six shuffled replay passes over the data available at that point. A longer run also introduces new scenes. The comparison does not isolate training duration alone.

### Optional neural policies

[Discrete PPO and SAC](../studies/neural.py) choose among the same allowed top, side and push actions. PPO updates on a fresh episode. Discrete SAC uses two critics, target networks and a replay buffer. They leave joint control to the existing planner. The [smoke runs](../results/neural/) use two training tasks and one held-out task per method. They check execution and the update path only. Omit `--smoke` for a longer experiment.

```bash
python -m studies.neural ppo --smoke --out outputs/ppo
python -m studies.neural sac --smoke --out outputs/sac
```

## Rebuild the tables

`make check` audits the supplied logs and recomputes the summary tables in a temporary directory. `make figures` rebuilds the tracked figures and tables. For fresh study folders, run `python -m studies.figures --root outputs --out outputs/summary` after completing the four study commands and early checkpoints. Search times include planning and revalidation. XY errors use successful placements only. Use the [camera guide](camera.md) for the offline calibration check.
