# MIE1075 — Experimental extensions

These are **additional research prototypes**, not replacements for the group's original four Python scripts, trained weights or 30 recorded trials. The original implementation is credited as the starting point; the extension adapts `mie1075_batch_trials.py` and reuses the team's geometry and control helpers. Do not describe the new capabilities as successful before running and inspecting the real outputs.

## Quick start (recommended: Google Colab)

1. Extract this ZIP into the existing `Tabletop-Robot/` repository root (alongside the four original Python scripts). Do not overwrite the original checkpoint or CSV.
2. Commit the new files on a separate branch. Open `MIE1075_Extended_Evaluation.ipynb` in Colab. Set `BRANCH` to the branch you pushed (or `main` after merging). Run setup and pure unit tests.
3. Run the small smoke experiment first. Then run the original-pipeline robustness experiment and paired ablation. Optional perception, clutter, side grasp, RRT, pushing and learning are separate cells. Inspect failures; do not claim all cases succeed.
4. Download the results ZIP produced by the final cell. Use observed results, not estimates, for the report. Save the Git commit SHA, package versions and seeds with the experiment.

Colab dependencies used in the original successful demo: Python 3.13, PyBullet 3.2.7 and Ultralytics 8.4.224. Package availability can change. CPU inference is selected for the extension. Existing Mac x86_64 PyTorch fusion crash remains unresolved.

## Commands

From the repository root in a compatible Python environment (the saved checkpoint is auto-discovered):

```bash
python -m pip install pybullet==3.2.7 ultralytics==8.4.224 pandas matplotlib scikit-learn
python test_mie1075_extensions.py
mkdir -p outputs/extensions
# Smoke test: 3 trials total
python mie1075_extended_trials.py --experiment robustness --trials 1 --seeds 1076 --out outputs/extensions/smoke.csv
# Original pipeline, 90 new scenes; do not overwrite original CSV
python mie1075_batch_trials.py --trials 10 --seed 1076 --out outputs/extensions/robustness_1076.csv
python mie1075_batch_trials.py --trials 10 --seed 1077 --out outputs/extensions/robustness_1077.csv
python mie1075_batch_trials.py --trials 10 --seed 1078 --out outputs/extensions/robustness_1078.csv
# Paired experiments
python mie1075_extended_trials.py --experiment ablation --objects box bottle --seeds 1076 --trials 3 --out outputs/extensions/ablation.csv
python mie1075_extended_trials.py --experiment clutter --seeds 1076 --trials 3 --images --out outputs/extensions/clutter.csv
python mie1075_extended_trials.py --experiment side --seeds 1076 --trials 1 --images --out outputs/extensions/side.csv
python mie1075_extended_trials.py --experiment rrt --seeds 1076 --trials 1 --images --out outputs/extensions/rrt.csv
python mie1075_perception_push.py --experiment perception --seed 1076 --trials 3 --images --out outputs/extensions/perception.csv
python mie1075_perception_push.py --experiment push --seed 1076 --trials 3 --images --out outputs/extensions/push.csv
python mie1075_extension_analysis.py mie1075_final_results.csv outputs/extensions/*.csv --out outputs/extensions/analysis
```

Use a fresh output directory for repeat runs. The extension scripts refuse to overwrite existing CSVs; the original batch script does not, so always choose a new output path. Original batch experiments keep the original inference/device behavior. The extension fork adds CPU inference, more logging and optional controls; compare extension variants with each other, not directly as if they were identical to the original batch results. Use `--weights /path/to/best.pt` if needed.

## Experimental definitions

| Experiment | What is implemented | What is not established |
| --- | --- | --- |
| Robustness | Original pipeline with three new seeds (same scene distribution) | Real-world generalization |
| Ablation | Same scene/weights; box: 2x2 localization and release modes; cup/bottle: release only | A causal claim before paired results are examined |
| Multi-object/clutter | Target plus two different-class static distractors; filter by requested class, execute pick-and-place, record sampled contact and clean success | Dense clutter, moving objects, collision-free guarantees |
| Unknown/empty | Known-class false-accept rates on unseen sphere and empty scene at several confidence thresholds; target detection IoU on single/multi scenes | Open-vocabulary detection or reliable OOD rejection |
| Pose | Upright square box yaw from a minimum-area rectangle fitted to top-face RGB-D points; symmetry-aware error modulo 90 degrees | Unconstrained 6D pose, DenseFusion, cylinder yaw |
| Side grasp | New horizontal approach from +X, actual motor commands, lift/contact/release verification | A validated side-grasp policy |
| RRT | Plan and execute sampled joint-space routes to initial approach and during held-object carry; IK descent, grasp, lift, release and retreat remain | Full collision-free pick-and-place, self-collision proof or dynamics-aware planning |
| Push | Closed-jaw +X box push with recorded contact, displacement, target error, tabletop contact and release | General pushing policy, cluttered push or learned pushing |
| Grasp learning | Optional logistic regression predicting successful lift conditional on reaching grasp stage, from pre-grasp inputs, with seed-held-out evaluation | Learned grasp selection in the control loop, calibrated probability, Dex-Net |
| Hardware | Not provided | Physical-robot validation requires actual equipment and safety review |

### Ablation protocol

- Reuse the same object, starting coordinates, yaw and camera seed for every variant. The scene generator has been checked against all 30 original records.
- `top0` = bounding-box-center depth; `top1` = box top-face depth with the original fallback if the depth-based estimate is rejected.
- `adaptive0` = fixed nominal 25 mm TCP-to-object-center offset, derived from the original top-grasp target; same 12 mm clearance target. This is an explicit **new control**, not a recovered historical algorithm.
- `adaptive1` = measured held-object offset (simulator state). Keep the original clearance safety check for both variants, and include rejected releases as failures.
- Report localization error on all trials where it is measured, placement error on successful trials only, and failure stage counts. Report paired discordant outcomes, not just aggregate rates. `localization_method` shows whether a top-face attempt fell back to the bbox center.
- Static distractors are at separated positions; contacts are sampled every 20 physics steps in clutter mode. `clean_success` requires ordinary placement success and no sampled distractor contact, not a proof of collision-free operation.
- The original success condition requires final horizontal error < 0.04 m, table contact, and no robot-object contact, after successful lift and transport. The extension uses unrounded errors for the threshold (the original records rounded errors).
- RRT planning saves/restores the scene, checks joint limits, sampled robot/table and obstacle contacts, and uses a rigid held-object proxy for carry planning. Execution uses motors and checks sampled contacts, grip and tracking. Some phases still use IK. Planning can fail or consume its bounded search budget; this counts as failure. The planner ignores some near-base table contacts as the original planner does and does not explicitly check all robot self collisions.

### Learning (optional; run only after collecting enough actual data)

```bash
python mie1075_extended_trials.py --experiment side --seeds 1076 1077 1078 --trials 10 --out outputs/extensions/learning_trials.csv
python mie1075_grasp_learning.py outputs/extensions/learning_trials.csv --test-seeds 1078 --out outputs/extensions/learned
```

No model is pretrained here. The predictor uses only information available before grasp (detector confidence, box size, estimated XY, object class, approach, planning variant, distractor count and localization method). It excludes detection/approach failures because its target is *conditional lift success*. It refuses to train if there are insufficient positive/negative cases in held-out data. Compare to the majority baseline. Do not load untrusted serialized models. Additional data and an independent prospective test are needed before using it to choose a grasp.

## Files and provenance

- `mie1075_extended_trials.py`: new trial variants and executed RRT approach/carry.
- `mie1075_perception_push.py`: multi-object perception, unknown/empty negatives, upright-box yaw scoring and push prototype.
- `mie1075_extension_analysis.py`: real CSV analysis and figures, paired comparisons, Wilson intervals (descriptive; small samples and paired designs limit interpretation).
- `mie1075_grasp_learning.py`: optional conditional grasp-outcome learner.
- `test_mie1075_extensions.py`: pure/mocked unit tests.
- `MIE1075_Extended_Evaluation.ipynb`: Colab runner, no fabricated outputs.
- `EXTENSIONS.md`: this guide.

## Validation status at delivery

- Python syntax checked for all added scripts.
- Six unit checks passed: seed sequence (all 30 recorded original scenes), distractor spacing, yaw symmetry, IoU, original metrics, and paired counts. PyBullet/Ultralytics imports were stubbed for these *pure* tests because those packages were not available in the authoring container.
- Original CSV analysis ran and reproduced 9/10 cup, 10/10 bottle, 10/10 box.
- **No new physics trial, model inference, actual side grasp, RRT execution, pushing result or learned model was validated in this authoring environment.** The Colab workflow is the next required test. Do not report results until measured. Original recorded demo evidence and CSV are unchanged.
