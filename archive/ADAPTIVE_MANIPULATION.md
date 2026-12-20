# MIE1075 — Adaptive manipulation follow-up

This is an additive experiment package for the existing Tabletop-Robot repository. It reuses the original detector, PyBullet scene, physics, depth unprojection and existing extension helpers. No previous source file, checkpoint or result CSV is replaced. Run in Colab or another working simulation environment, not on physical hardware.

## What changes

| Module | Previous issue | New implementation | Evidence at delivery |
| --- | --- | --- | --- |
| Multi-object fetching | No completed multi-object CSV | Target plus two distinct static distractors, class-specific YOLO selection, depth localization, IoU scoring against simulator labels, sampled contact monitoring and clean placement | Code and pure tests only |
| Side grasp | All 90 previous side trials failed in approach with `IK target not reached` | 36 candidate combinations: six approach azimuths, two wrist rolls, three heights; robot-facing approach first; multi-start IK, joint limits, FK position/orientation checks, sampled collision checks and motor-driven motion | Geometry tests only; actual success rate unknown |
| Grasp-or-push | Separate grasp and push demos; no closed-loop policy | RGB-D clearance and IK feasibility select GRASP, PUSH or STOP. Push uses the earlier physical +X box primitive; re-render, re-localize and replan in the **same** scene before grasping | Rule tests only; closed-loop success unverified |

The policy is hybrid AI perception + geometric rules, not a learned action-selection model. Known object dimensions and expected distractor classes are controlled-scene assumptions. Simulator body IDs are used for physics, collision checking and evaluation; the held-object offset for release uses simulator pose, like the existing implementation. Segmentation labels are used only for target-scoring, not action selection. Pushing is limited to upright boxes, one +X push and a bounded workspace. Collision checks sample paths and contacts; they do not prove continuous collision freedom, check all self collisions, or guarantee safety. A STOP or failed trial is a valid result, never silently replaced by a successful top grasp. The side repair is a hypothesis to test, not a claimed solution to all IK failures.

## Run in Colab

Upload `MIE1075_Adaptive_Manipulation.ipynb` to Colab. Use the existing `/content/Tabletop-Robot-extensions` checkout if its original dependencies match; otherwise clone into a separate directory. The notebook can upload/extract this update ZIP if the new files are not present. It writes each run to a unique `outputs/adaptive_<timestamp>/` directory, preserving prior results. Run setup, tests, then each experiment cell separately. Do not overwrite old CSV files.

Manual commands from the repository root (after installing `pybullet==3.2.7`, `ultralytics==8.4.224`, `pandas` and using the existing `best.pt`):

```bash
python test_mie1075_adaptive.py
mkdir -p outputs/adaptive_validation
# Paired single-object and three-object scenes, one trial per class: 6 rows.
python mie1075_adaptive_manipulation.py --experiment multi --seeds 1076 --trials 1 --images --out outputs/adaptive_validation/multi.csv
# Paired top and repaired side: 6 rows. A side failure remains a side failure.
python mie1075_adaptive_manipulation.py --experiment side --seeds 1076 --trials 1 --images --out outputs/adaptive_validation/side.csv
# Three policies/scenes per upright box: 9 rows for 3 independent box scenes.
python mie1075_adaptive_manipulation.py --experiment adaptive --objects box --seeds 1076 --trials 3 --images --out outputs/adaptive_validation/adaptive.csv
```

To benchmark the **older** clutter workflow separately, use the existing script:

```bash
python mie1075_extended_trials.py --experiment clutter --seeds 1076 --trials 3 --images --out outputs/adaptive_validation/legacy_clutter.csv
```

This older script uses a different random draw count and different motion logic; do not pool it with the new paired experiment. In the new script `scenes(seed,10)` is always generated before taking the first N trials per class. This matches the scene ordering used in the previous 90-scene side learning evaluation (not the older one-trial-per-class run). Increase `--trials` to at most 10 and use new output paths. A new top control is recorded because the planner and localization are changed; do not compare success rates against the earlier side experiment as if only orientation changed.

## Read the output

- `success`: correct target IoU >= 0.5, successful lift/carry and placement (final XY error < 4 cm, object on table, no remaining robot contact), no sampled table/distractor contact, and successful push verification when push was selected.
- `placement_success`: physical placement check alone; `target_correct` separates target selection from placement. `missing_distractors` records detected target even if a known distractor was missed, and stops manipulation if the expected scene is not observed completely.
- `candidate_count`, `azimuth_deg`, `wrist_roll_deg`, `stage`, `error`: side-planning and execution diagnosis. A plan does not mean a successful grasp; actual motor tracking, contact, lift, carry and release must pass.
- `decision_trace`: GRASP, PUSH -> GRASP, or STOP (CSV stores lowercase). `redetected`, `visual_push_dx_m`, `clearance_before_m`, `clearance_after_m`, `push_success`, `push_displacement_m`, and `push_final_error_m` distinguish a successful push from successful complete fetching.
- Images `before.png`, `after_push.png` (when reached), `final.png`: actual captured states, including failed runs. They are not video recordings.

### Adaptive test design

The controlled box scenes are clamped to x <= 0.55 m and y <= 0.02 m with zero yaw. The bottle distractor is either 18 cm away (clear) or 7.8 cm away (tight), along +Y. The same tight scene is used for the direct-only policy and adaptive policy. The direct-only guard can reject an unsafe grasp without attempting it; this is a **policy rejection**, not an empirical failed physical grasp. The adaptive policy attempts a single push only if the estimated centerline and workspace are clear, then requires fresh detection, at least 3.5 cm of perceived +X movement, and a new feasible grasp before moving again. Its physical push must also pass the recorded displacement/contact/endpoint checks for full-task success. It may fail due to detector occlusion, insufficient clearance, IK, contact, slipping or placement errors. Report the actual observed counts and rejection reasons.

## Validation at delivery

- Exact local dependency file Git blob hashes match the current GitHub main files: `mie1075_batch_trials.py` cb0ab4aebb45837ff90cf773dfec093d9cc26e09; `mie1075_make_dataset.py` 83b9e26a3496eca9012ac238926ad610f74801e3; `mie1075_extended_trials.py` e6f247e0f27e876fc69d21ae4cfbfcffec81e508; `mie1075_perception_push.py` 711ea8a8632ee7fb9bb81be3a990aa4676f62301.
- The supplied `learning_trials.csv` contains 90 previous side failures at approach, all `IK target not reached`, and 83/90 successful top runs.
- Python syntax checked. Eight pure geometry/decision/scene-order tests passed in the authoring environment with PyBullet quaternion math substituted by SciPy and imports stubbed (no physics or model inference). Actual PyBullet tests, model inference and new motion executions must be performed in Colab; neither PyBullet nor Ultralytics was available in the authoring environment, and PyBullet installation failed there.
- No new success-rate claim, no fake CSV, no retraining of YOLO, no modification to existing evaluation data.
