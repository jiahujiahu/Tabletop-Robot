# Extended experimental evaluation

MIE1075 · Group 9 · Recorded Colab experiments, December 2026

This directory preserves the measured results of the experimental extensions to the original tabletop robot. All results are from the supplied Colab exports, not simulated statistics generated for this document. The original 30-trial CSV, trained detector and original scripts remain unchanged. The extensions are research prototypes; their results should not be presented as guarantees of real-world performance.

## Results at a glance

| Evaluation | Recorded outcome | Scope |
| --- | --- | --- |
| Original pick-and-place | 29/30 (96.7%) | Seed 2026 |
| Additional robustness | 83/90 (92.2%) | Seeds 1076, 1077, 1078 |
| Combined main evaluation | **112/120 (93.3%)** | Four seeds, 40 scenes per class |
| Box localization ablation | 1.977 to 0.115 cm (94.2% reduction) | Three matched scenes; preliminary |
| Adaptive release ablation | Mean clearance closer to 12 mm; unchanged success counts | Two measured clearances per successful condition |
| Upright box yaw | 1.35° mean symmetry-aware error | Three distinct ablation scenes |
| Straight-line box pushing | 3/3; 0.719 cm mean final XY error | Separate three-trial prototype |
| Executed RRT approach/carry | 3/3; IK control 3/3 | Three paired scenes without clutter |
| Top vs. side grasp | 83/90 vs. 0/90 | 90 matched scenes, 180 runs |
| Conditional lift predictor | 66.7% accuracy vs. 96.7% majority baseline | 30 held-out examples; not deployed |
| Multi-object tests | V3 automatic 23/27 | Expanded controlled static-distractor scenes |
| V3 automatic single-object grasp | 26/27 (96.3%) | 27 matched grasp groups |
| V3 restricted push-to-grasp | 9/9 | Nine controlled box groups |
| Unknown-object tests | No recorded results | Pending |

## 1. Main robustness evaluation

The original batch pipeline was used for 90 additional trials with the same scene-generation distribution and saved detector checkpoint. The object, initial position, yaw and camera parameters vary. These tests extend coverage within the simulator, not to new object shapes, physical hardware or complex clutter.

| Seed | Cup | Bottle | Box | Overall |
| --- | ---: | ---: | ---: | ---: |
| 2026 (original) | 9/10 | 10/10 | 10/10 | 29/30 (96.7%) |
| 1076 | 9/10 | 10/10 | 10/10 | 29/30 (96.7%) |
| 1077 | 7/10 | 10/10 | 8/10 | 25/30 (83.3%) |
| 1078 | 9/10 | 10/10 | 10/10 | 29/30 (96.7%) |
| Combined | 34/40 (85%) | 40/40 (100%) | 38/40 (95%) | 112/120 (93.3%) |

| Cohort | Successes / trials | Mean final XY error (successful trials) |
| --- | ---: | ---: |
| Original | 29/30 | 0.957 cm |
| Additional | 83/90 | 1.055 cm |
| Combined | 112/120 | 1.030 cm |

Final XY error is calculated only for successful trials; failure counts are reported separately. The main success criterion is completion of lift and transport, placement within the 4 cm horizontal tolerance, tabletop contact and no remaining robot-object contact. The original CSV records rounded errors. No repeated validation or variant runs are added to this main denominator.

![Success by seed](figures/robustness_by_seed.png)

![Success by object](figures/robustness_by_object.png)

![Placement error](figures/placement_error.png)

### Failure analysis

Across the 120 main trials, seven failures occurred during lifting (six cups and one box), and one box failed to establish contact with both fingers during grasping. The 90 additional trials alone had six lift failures and one grasp failure. No failure was recorded at detection, transport or release in this main cohort. This points to grasp acquisition and retention as the primary observed bottlenecks. The logs establish the stage and reported symptom, not the underlying physical cause; friction, contact geometry and grip stability are candidates for further controlled investigation.

![Failure stages](figures/failure_stages.png)

See [individual failure records](tables/main_failures.csv) and [failure counts](tables/main_failure_counts.csv).

## 2. Paired ablation: localization and release

The ablation contains 18 runs across six distinct scenes: three box scenes with four variants each, and three bottle scenes with two release variants each. Variants reuse the same starting pose and camera configuration within each comparison. `top0` uses bounding-box-center depth; `top1` uses top-face depth with fallback. `adaptive0` uses a new nominal 25 mm TCP-to-object-center offset; `adaptive1` measures the held-object offset from simulator state. Both target 12 mm bottom clearance. The fixed variant is a defined control, not a reconstruction of the historical implementation.

| Object / method | Fixed release | Adaptive release | Mean XY localization error |
| --- | ---: | ---: | ---: |
| Box, bounding-box center | 0/3 | 0/3 | 1.977 cm |
| Box, top-face depth | 2/3 | 2/3 | 0.115 cm |
| Bottle, bounding-box center | 2/3 | 2/3 | 2.168 cm |

In each box release condition, two of three matched scenes changed from failure to success with top-face localization; the third failed under both methods. The mean localization error fell by approximately 94.2%. This is a descriptive result from three scenes, not evidence of statistical significance or broad generalization.

![Paired localization error](figures/ablation_localization.png)

| Object | Fixed mean clearance | Adaptive mean clearance | Target |
| --- | ---: | ---: | ---: |
| Bottle | 7.79 mm | 12.01 mm | 12 mm |
| Box (top-face) | 15.15 mm | 11.99 mm | 12 mm |

Each displayed clearance mean is based on two trials reaching the release stage. Box bounding-box-center conditions never reached release and are not assigned a zero clearance. Adaptive release brought the observed mean closer to the target but did not improve success counts in this small experiment. The use of simulator state limits claims about sensor-only control.

![Release clearance](figures/ablation_release.png)

The same three upright box scenes yielded a mean yaw error of 1.35 degrees modulo 90-degree square symmetry. The yaw value is deduplicated across the four variants per scene. This is constrained planar orientation estimation, not unrestricted 6D pose recovery or a demonstrated improvement in grasp selection.

## 3. Non-prehensile pushing

The prototype attempts to push a box along +X by a nominal 8 cm, without grasping or attaching the object. All three trials logged contact, tabletop support, release and successful completion. The reported final XY error is relative to the commanded target computed from the perceived position, not simply the absolute difference between 8 cm and the measured X displacement.

| Trial | Actual X displacement | Final XY error | Outcome |
| --- | ---: | ---: | --- |
| 1 | 7.505 cm | 0.454 cm | Success |
| 2 | 7.368 cm | 0.794 cm | Success |
| 3 | 8.970 cm | 0.910 cm | Success |
| Mean | 7.948 cm | 0.719 cm | 3/3 |

![Pushing displacement](figures/pushing_displacement.png)

This validates a small straight-line pushing primitive, not arbitrary directions, automatic grasp-or-push selection, or a closed-loop push-then-grasp policy.

## 4. RRT-based approach and carry execution

The extended pipeline executes sampled joint-space waypoints during approach and carry; descent, grasping, lifting, release and retreat still use IK-based control. Both the IK control and RRT variant succeeded on all three matched scenes. Each successful RRT approach and carry recorded two waypoints.

| Object | IK placement error | RRT placement error |
| --- | ---: | ---: |
| Cup | 0.386 cm | 0.615 cm |
| Bottle | 0.772 cm | 1.746 cm |
| Box | 0.195 cm | 0.175 cm |
| Mean | 0.451 cm | 0.846 cm |

![RRT comparison](figures/rrt_comparison.png)

RRT execution is demonstrated in these simple cases, but does not improve average placement accuracy here. These tests do not establish an advantage in clutter, a full collision-free motion guarantee, or continuous self-collision checking. The original 30-trial pipeline remains IK-based; the original pre-grasp planning experiment is distinct from this execution extension.

## 5. Side-grasp evaluation and learning experiment

The full paired set evaluates 90 scenes, each with a top and a side approach. Top grasp succeeds in 83/90 (cup 25/30, bottle 30/30, box 28/30); side grasp succeeds in 0/90. Every side failure is recorded at approach with an IK target-not-reached error. The specific root cause has not been established; approach direction, target orientation and IK initialization are candidate issues. The six-row pilot is retained separately, not pooled with the 180 full-set rows.

![Top versus side](figures/side_grasp_comparison.png)

A logistic regression classifier was trained to predict lift success **conditional on reaching the grasp stage**. All side trials fail earlier and are excluded. Training uses seeds 1076/1077 (60 samples); held-out evaluation uses seed 1078 (30 samples, 29 successes and one failure).

| Metric | Value |
| --- | ---: |
| Accuracy | 66.67% |
| Majority baseline accuracy | 96.67% |
| Balanced accuracy | 34.48% |
| ROC-AUC | 0.5517 |
| Brier score | 0.2100 |
| Confusion matrix (rows actual, columns predicted; failure, success) | [[0, 1], [9, 20]] |

The classifier misses the only held-out failure and falsely rejects nine successful lifts. This is an exploratory negative result, not a useful deployed grasp policy. More diverse failure examples, independent evaluation and calibration are needed. The serialized model is intentionally excluded; predictions and metrics are preserved without loading any pickle.

## 6. Data layout and counting policy

| Directory / file | Contents |
| --- | --- |
| `robustness/` | Three original additional-trial CSVs, one per seed |
| `ablation/` | All 18 paired variant records |
| `pushing/` | Three pushing records |
| `rrt/` | Six paired execution records |
| `side_grasp/` | Six-row pilot and full 180-row paired set (also learning source data) |
| `grasp_learning/` | Held-out probabilities and recorded evaluation metrics |
| `validation/` | Three smoke checks, not independent main trials |
| `provenance/` | Original runtime metadata, source archive and file hashes |
| `tables/` | Recomputed summary tables and failure records |
| `figures/` | Recomputed charts |
| `examples/` | Two selected recorded experiment images (illustrative frames, not proof of full motion) |

The earlier archive and later archive have byte-identical overlapping raw robustness, ablation, smoke and metadata files. Each is kept only once. Derived summaries are rebuilt rather than copied twice. The original `../mie1075_final_results.csv` is referenced in place and not duplicated in this package. Side-grasp pilot scene IDs cannot be matched by seed and trial number alone because the scene generator's sequence depends on the trial count. Matching on actual scene coordinates, yaw and camera seed identifies two overlapping pilot rows (one cup scene, two variants); the remaining pilot scenes differ from the full-set trial-1 scenes. Pilot rows remain as separate raw evidence but are not added to the full-set counts. No smoke, ablation, RRT, pushing or side-grasp rows are added to the 120 main trials. Missing numeric values denote unavailable measurements, not zero error.

The latest archive also contained redundant derived outputs, more scene images and a serialized learning model. Those are omitted here to keep the repository compact. No raw failure rows were removed. The [source manifest](provenance/source_manifest.json) records the exact archive hashes and archived file hashes.

## 7. Reproduction and provenance

The recorded source commit is `645f6aadf63bf07b5e2a291c760b75e2e08fedb0`. See [runtime metadata](provenance/run_metadata.json) for recorded Python and package versions. The original evaluation CSV is identified by Git blob `8cd784bc0faac74a433225ec8854649fa4a2440f`. Run commands and prototype limitations are documented in [EXTENSIONS.md](../EXTENSIONS.md).

To regenerate descriptive tables and charts without retraining or running PyBullet, execute from the repository root:

```bash
python -m pip install pandas numpy 'matplotlib>=3.9'
python evaluation/reproduce_analysis.py
```

The script reads the preserved raw CSVs and original root CSV, and rewrites only generated tables and figures. To reproduce physical trials separately, use `MIE1075_Extended_Evaluation.ipynb` with the recorded source commit and fresh output paths. This earlier results package does not change the algorithms, retrain a detector or rerun physics. A later [adaptive manipulation evaluation](adaptive_manipulation/README.md) records preliminary multi-object, revised side-grasp and rule-based grasp-or-push results. Its restricted push-to-grasp tests did not complete. Unknown-object results and real hardware tests remain unavailable.

## 8. Later adaptive manipulation follow-up

The [December 9 adaptive evaluation](adaptive_manipulation/README.md) adds 21 condition records (18 distinct stored payloads), including matched single/multi-object controls, three revised side-grasp tests and nine adaptive-policy condition records. Multi-object fetching completed 2/3, revised side grasp completed 1/3 (approach 3/3), and clear adaptive grasp completed 3/3. All three blocked adaptive push attempts aborted on distractor contact. These results are separate from the 120-trial main evaluation and do not overwrite the legacy side-grasp records. See the linked report for failure analysis, figures, raw-data mapping and reproduction.

## 9. Adaptive manipulation V2 repair

The [V2 evaluation](adaptive_manipulation_v2/README.md) preserves V1 and adds a matched 21-condition follow-up (18 distinct payloads). Restricted push-to-grasp improved from 0/3 to 3/3, and side-grasp full-task completion from 1/3 to 3/3. The mean successful final placement errors were 0.363 and 0.189 cm respectively. Multi-object fetching remains 2/3; bottle top-grasp planning is unresolved. No V2 cases are added to the original 120-trial evaluation. See the linked report for provenance, figures, failures and exact CSV reconstruction.

## 10. Adaptive manipulation V3 expanded validation

The [V3 evaluation](adaptive_manipulation_v3/README.md) records all 162 expanded and 18 smoke condition executions. Automatic single-object grasp succeeded in 26/27 versus fixed-top 18/27; automatic multi-object grasp succeeded in 23/27 versus fixed-top 17/27. Across 54 matched comparisons, 14 previously failed cases were recovered and no successful top case regressed. Restricted box push-to-grasp completed 9/9, with mean final error 0.350 cm and no recorded distractor or robot-table contact. The five automatic-grasp failures remain available, together with all intentionally rejected controls. See the linked report for scope, data, figures and reproduction. These variant executions share scenes and are **not** added to the historical 120-trial main denominator.
