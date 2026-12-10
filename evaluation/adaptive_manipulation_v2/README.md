# Adaptive Manipulation V2 — recorded evaluation

University of Toronto · MIE1075 · Group 9 · December 9, 2026 (Toronto)

## Summary

This follow-up evaluates the V2 repair against the same three restricted-clearance box scenes and the same three side-grasp and single/multi-object scenes used in [V1](../adaptive_manipulation/README.md). It demonstrates a completed push-to-grasp feedback loop and bilateral-contact side grasps for all three known objects in the tested cases. It does not replace or enlarge the original 120-trial evaluation.

| Condition | V1 | V2 | V2 mean final XY error (successful cases) |
| --- | ---: | ---: | ---: |
| Restricted push-to-grasp | 0/3 | 3/3 | 0.363 cm |
| Side grasp | 1/3 | 3/3 | 0.189 cm |
| Clear adaptive direct grasp | 3/3 | 3/3 | 0.295 cm |
| Multi-object fetching | 2/3 | 2/3 | 0.415 cm |
| Single-object / top control | 2/3 | 2/3 | 0.687 cm |
| Blocked direct-only control | 0/3 | 0/3 | Not applicable (guard rejected) |

## 1. Method and matching

V2 adds closed-hand push planning with sampled robot and box-proxy collision screening, multiple candidate pushing directions and wrist yaws, actual per-step contact monitoring, multiple grasp offsets/heights/orientations, and simulated finger proximity screening. After a physical push, the policy captures fresh RGB-D imagery, verifies perceived progress and plans the grasp in the same scene. See [V2 methods](../../ADAPTIVE_MANIPULATION_V2.md). The recorded run used seed 1076, three box scenes for the adaptive experiment and one scene per object for each of the side and multi-object experiments. All 21 V1/V2 condition records match by experiment, variant, object, seed, trial, camera seed, initial position and yaw (numeric roundoff tolerance 1e-10). The three legacy side cases match scene parameters within 1e-6 and the same camera seeds. Changes are bundled, not an isolated component ablation.

## 2. Restricted push-to-grasp

![Matched V1/V2 push outcomes](figures/push_to_grasp_before_after.png)

All three V1 cases aborted during pushing on distractor contact. All three V2 cases recorded `push_success=True`, `redetected=True`, `decision_trace=push -> grasp`, successful lift, transport, release and final task verification, with no recorded distractor or prohibited table contact. The table-contact flag here is a prohibited robot/table contact indicator; the separate `on_table` result verifies that the object is on the table. The three V2 direct-only controls were intentionally rejected by the guard, not failed physical grasp attempts.

| Box trial | Direction-projected displacement | Push endpoint error | Final placement error | Clearance before / after |
| --- | ---: | ---: | ---: | ---: |
| 1 | 8.688 cm | 0.697 cm | 0.343 cm | 8.560 / 42.221 mm |
| 2 | 8.190 cm | 0.649 cm | 0.301 cm | 10.277 / 41.466 mm |
| 3 | 8.764 cm | 0.664 cm | 0.445 cm | 7.772 / 45.781 mm |
| Mean | 8.547 cm | 0.670 cm | 0.363 cm | 8.870 / 43.156 mm |

![Estimated clearance](figures/push_clearance.png)

All three estimated clearances rose above the 18 mm threshold. All accepted push plans used the first candidate (+X, 90-degree wrist yaw); this does not validate alternate directions or identify which individual change caused the improvement. The actual push dynamics, image re-detection and final placement were verified by recorded simulation flags; the proxy used for pre-screening is not a physical prediction. No continuous collision-free guarantee is made.

### Recorded visual evidence — box trial 1

The following frames illustrate the same recorded scene, before push, after push and after final placement. They are still images, not a continuous trajectory recording.

| Before | After push | Final |
| --- | --- | --- |
| ![Before](examples/adaptive_images__1076_box_1_adaptive_blocked__before.png) | ![After push](examples/adaptive_images__1076_box_1_adaptive_blocked__after_push.png) | ![Final](examples/adaptive_images__1076_box_1_adaptive_blocked__final.png) |

## 3. Side-grasp repair

![Three matched versions](figures/side_grasp_versions.png)

The legacy implementation failed all 90 side cases at approach; only the three matching legacy cases enter this chart. V1 passed approach in all three cases but completed only the box. V2 completed each of the three cases, each with two recorded physical finger contacts (links 9 and 10), successful lift, transport and release.

| Object | Legacy | V1 | V2 | V2 final XY error | V2 axial / height offsets |
| --- | --- | --- | --- | ---: | ---: |
| Cup | Approach failure | Contact failure | Success | 0.057 cm | 0 / 10 mm |
| Bottle | Approach failure | Contact failure | Success | 0.446 cm | 0 / 0 mm |
| Box | Approach failure | Success | Success | 0.064 cm | 25 / 14 mm |

The cup accepted its 15th candidate, while bottle and box accepted their first. The zero axial offset accepted for both cylinders is consistent with the previous offset being a contributor to contact failure; it does not prove causation because the repair also changed other search and checking logic.

## 4. Multi-object fetching and remaining failures

![Multi-object comparison](figures/multi_object_outcomes.png)

The requested target was correctly identified in all three multi-object cases. Cup and box completed without recorded distractor contact; bottle failed the top-grasp feasibility screen in single- and multi-object conditions. The V2 top-control and single-object payloads are identical for the three objects and are stored once. The bottle failure appears in three condition records (two distinct payloads), not three independent scenes. Each reports 25 rejected candidates: 2 at waypoint 0, 4 at waypoint 1 and 19 at waypoint 2, all classified as IK-or-collision rejections. The logs do not separate IK from collision as a definitive root cause. The bottle's successful side grasp is a promising alternative, but automatic top-to-side fallback is not implemented or validated here. See [failure details](tables/failure_details.csv).

## 5. Scope and limitations

- The 21 condition records represent 18 distinct outcome payloads, with repeated top controls mapped to their original experiment labels. V1/V2 and legacy comparisons reuse scenes by design. No additional independent main trials are claimed.
- Side grasp has only one tested scene per object; the restricted feedback loop has only three box scenes. No general success-rate estimate or statistical significance is claimed.
- The policy uses learned YOLO perception plus geometry-based decisions, not a trained action policy. Known shapes, simulated collision body IDs and simulator state for held-object release are used. The screening is sampled and does not establish unrestricted clutter handling, continuous collision freedom, full 6D pose estimation, or physical robot safety.
- Bottle top-grasp feasibility remains unresolved; automatic top/side selection and expanded validation are future work. The original 120-trial pipeline and its results are unchanged.

## 6. Data and reproducibility

| Location | Contents |
| --- | --- |
| `data/trials.csv` | All 18 distinct V2 result payloads, including failures |
| `data/experiment_membership.csv` | 21 original condition labels, row order and payload IDs |
| `data/*matched_reference.csv` | Compact V1 and legacy comparison inputs; original full evidence remains in previous evaluation directories |
| `tables/` | Seven recomputed summaries, matched comparisons and failure tables |
| `figures/` | Four recomputed charts |
| `examples/` | 33 byte-distinct archived images; all 45 original image names mapped in `provenance/image_index.csv` |
| `provenance/` | Runtime metadata, original summary, source/code/archive hashes, image mapping |

Run from the repository root:

```bash
python -m pip install pandas numpy matplotlib
python evaluation/adaptive_manipulation_v2/reproduce_analysis.py
# Optional: recover and verify the original three CSV files byte-for-byte
python evaluation/adaptive_manipulation_v2/reproduce_analysis.py --restore-dir outputs/v2_restored
```

The analysis script verifies all three reconstructed CSV hashes before computing tables. The recorded Colab checkout was `99907b940579cd0c287c3fdad48c625b17f059b5`; the separately uploaded V2 script SHA-256 and detector checkpoint SHA-256 exactly match the recorded metadata. See [run metadata](provenance/run_metadata.json) and [source manifest](provenance/source_manifest.json). The checkout SHA alone does not identify the uploaded V2 script. The source files are included unchanged in this update. No new physical simulation was run in preparing the results package. To repeat simulation in a working environment, use the V2 notebook or the commands in the V2 methods document with fresh output paths.
