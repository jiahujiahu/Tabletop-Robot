# Adaptive manipulation — preliminary experimental evaluation

**MIE1075 · Group 9 · Recorded Colab run, December 9, 2026 (Toronto)**

This follow-up evaluates target selection with distractors, a revised side-grasp strategy, and a geometric grasp-or-push policy using the existing trained YOLO detector and PyBullet scene. It is separate from the [120-trial main evaluation](../README.md). The results demonstrate selected capabilities and expose remaining failure modes; they do not establish robust closed-loop pushing or collision-free manipulation.

## 1. Results at a glance

| Test condition | Correct target | Completed task | Key observation |
| --- | ---: | ---: | --- |
| Single-object control | 3/3 | 2/3 | Bottle rejected by grasp feasibility check |
| Multi-object | 3/3 | 2/3 | No recorded distractor contact |
| Revised top-grasp control | 3/3 | 2/3 | Identical recorded outcomes to single-object control |
| Revised side grasp | 3/3 | 1/3 | All three reached grasp stage; box completed |
| Adaptive, clear | 3/3 | 3/3 | Direct grasp selected and completed |
| Blocked, direct-only | 3/3 | 0/3 | Guard rejected direct grasp; no physical attempt |
| Adaptive, blocked | 3/3 | 0/3 | Push selected; all aborted on distractor contact |

The run contains **21 condition records**, including three shared single-object/top-control outcome payloads. There are 18 distinct stored payloads after exact deduplication; this is not an independent-scene count. Do not sum the conditions into a single success rate or add them to the original 120 trials.

A full task requires the requested target to be identified (IoU >= 0.5), successful manipulation and placement within 4 cm of the destination, tabletop contact after release, no remaining robot-object contact, no detected table/distractor contact under the implemented monitoring, and a verified push if one was selected. Missing numeric measurements are retained as missing, not set to zero.

## 2. Multi-object fetching

Three scenes (one cup, one bottle, one box) were tested with and without two different-class static distractors. The positions, yaw angles and camera seeds match across conditions. The detector returned three detections in every multi-object trial and the requested target passed the IoU test in all three. The robot successfully placed the cup and box in both conditions.

| Object | Single IoU | Multi IoU | Single task | Multi task | Multi placement error (success only) |
| --- | ---: | ---: | --- | --- | ---: |
| Cup | 96.14% | 95.91% | Success | Success | 0.766 cm |
| Bottle | 89.54% | 89.66% | Rejected | Rejected | — |
| Box | 96.02% | 95.87% | Success | Success | 0.064 cm |
| Mean / total | 93.90% | 93.82% | 2/3 | 2/3 | 0.415 cm |

![Paired multi-object outcomes](figures/multi_object_comparison.png)

![Target IoU](figures/target_iou_comparison.png)

The bottle was rejected at planning in both conditions (`No feasible grasp candidate`); neither run recorded distractor contact. This suggests the feasibility check or candidate generation warrants investigation, rather than attributing the failure to clutter. The exact reason no candidate passed is not isolated by this CSV. Zero sampled distractor contacts in three trials is encouraging but does not guarantee continuous collision freedom.

Example frames from the successful multi-object box trial (before and final; actual recorded images, not a continuous video):

| Before | Final |
| --- | --- |
| ![Box with distractors](examples/multi_1076_box_1_multi_before.png) | ![Box placed](examples/multi_1076_box_1_multi_final.png) |

## 3. Side-grasp revision: matched comparison

The previous full side-grasp study recorded 0/90 successes, all failing during approach with an IK target-not-reached error. For a fairer preliminary comparison, we matched the three new trials against the old full-set records using seed, trial, object, starting coordinates, yaw and camera seed. All three matches are verified. The revised method uses multi-direction side candidates, wrist rotations, multiple heights, multi-start IK and FK/collision checks; localization and motion execution also changed. It is not a single-variable ablation of orientation alone.

| Object | Legacy matched stage | Revised stage | Revised result | Revised placement error |
| --- | --- | --- | --- | ---: |
| Cup | Approach (IK error 0.168 m) | Grasp | No two-finger contact (0 contacts) | — |
| Bottle | Approach (IK error 0.231 m) | Grasp | No two-finger contact (0 contacts) | — |
| Box | Approach (IK error 0.182 m) | Complete | Success (2 contacts) | 0.424 cm |
| Approach completed | 0/3 | 3/3 | | |
| Full task success | 0/3 | 1/3 | | |

![Matched before/after comparison](figures/side_grasp_before_after.png)

All revised trials reached or passed the grasp stage. The two remaining failures report `Both fingers did not contact object` and record zero contacts. This is evidence of a shift in the observed bottleneck from approach IK to grasp contact in these scenes, not proof of a generally solved IK problem. Grasp depth, fingertip alignment and grasp height are proposed investigation targets, not established causes. The revised top-grasp control succeeds on two of three scenes; the bottle is rejected by the new planner despite its legacy top control succeeding. The historical 90-scene side result remains unchanged; the revised side algorithm has not been evaluated on all 90 scenes.

![Recorded successful box side-grasp final frame](examples/side_1076_box_1_side_fixed_final.png)

## 4. Grasp-or-push policy

The policy combines AI perception with deterministic geometric rules. It chooses direct grasp when clearance and grasp feasibility allow it, otherwise considers an 8 cm +X push of an upright box. The test uses three box configurations, each evaluated under a clear scene, a restricted direct-only control, and the same restricted scene with adaptive pushing enabled. The direct-only control is deliberately prevented from pushing; its rejection is not a failed physical grasp.

| Box scene | Clear estimated gap | Restricted estimated gap | Clear adaptive | Restricted direct-only | Restricted adaptive |
| --- | ---: | ---: | --- | --- | --- |
| 1 | 108.39 mm | 8.56 mm | Grasp / success | Guard rejected | Push / contact abort |
| 2 | 108.28 mm | 10.28 mm | Grasp / success | Guard rejected | Push / contact abort |
| 3 | 105.93 mm | 7.77 mm | Grasp / success | Guard rejected | Push / contact abort |
| Mean | 107.53 mm | 8.87 mm | 3/3 | 0/3 | 0/3 |

![Policy outcomes](figures/adaptive_policy_outcomes.png)

![Estimated clearance and 18 mm guard](figures/adaptive_clearance.png)

The clear cases all chose grasp and placed the box with a mean final XY error of 0.295 cm. The blocked adaptive cases all selected push and recorded target contact (`push_contact=True`), but also recorded distractor contact and stopped during `push`. No blocked run reached fresh detection (`redetected=False`), a verified push (`push_success=False`), or final placement. The CSV does not record the precise contact pair or link, and the monitor can flag robot–distractor or target–distractor contact. It therefore cannot establish which caused the abort, whether it was the gripper's swept volume, or the achieved displacement. A separate earlier unobstructed pushing primitive succeeded in 3/3 trials; that does not establish success of this restricted closed-loop policy.

The key conclusion is that **both action branches were selected as intended in these controlled cases, but only direct grasp completed**. A successful push–re-detect–grasp sequence has not yet been observed. The policy is not learned action selection and is not the earlier exploratory lift-success classifier.

| Clear scene: final | Blocked adaptive: final (aborted) |
| --- | --- |
| ![Clear completed placement](examples/adaptive_1076_box_1_adaptive_clear_final.png) | ![Blocked push aborted](examples/adaptive_1076_box_1_adaptive_blocked_final.png) |

## 5. Failure analysis and next steps

| Recorded failure | Conditions / counts | What the evidence supports | Proposed next check |
| --- | --- | --- | --- |
| No feasible grasp candidate | Single 1/3; multi 1/3; top control 1/3 (single/top record shared) | Bottle is rejected before executing grasp in each condition | Log each IK/FK/path rejection; test alternative top candidates for bottle |
| Both fingers did not contact object | Revised side 2/3 | Cup and bottle reach grasp stage but record zero finger contacts | Search depth and height; record fingertip/object geometry and contact pairs |
| Direct-only control rejected | Blocked direct-only 3/3 | Intended policy rejection, no physical grasp attempted | Retain as matched control, not a physical failure |
| Distractor contact detected | Blocked adaptive 3/3 | Contact monitor aborted the push before re-detection | Record exact body/link and stage; check swept robot, gripper and target volume; test alternative feasible push paths |

All of the above are descriptive findings from small controlled tests. Do not claim statistical significance, generalized clutter handling, continuous collision freedom, or a completed push-to-grasp loop. Unknown-object evaluation, unrestricted 6D pose estimation and physical robot testing remain unvalidated. The existing 120-trial results describe a different, original top-grasp pipeline; do not report those results as the performance of the new adaptive policy.

## 6. Data layout, deduplication and provenance

- [`data/trials.csv`](data/trials.csv): 18 distinct result payloads, with all measurement fields preserved exactly as recorded.
- [`data/experiment_membership.csv`](data/experiment_membership.csv): 21 source rows, original experiment/variant labels and record IDs. Each source condition can be reconstructed without loss.
- [`tables/`](tables/): seven generated summaries, matched comparisons and failure records. Condition tables intentionally include all memberships; they are not independent-run aggregates.
- [`figures/`](figures/): five generated comparison plots. [`examples/`](examples/) contains 15 selected, hash-deduplicated real frames; the [image index](provenance/image_index.csv) records 16 original image paths.
- [`provenance/run_metadata.json`](provenance/run_metadata.json): original source commit, dependency blobs, script SHA-256 and package versions; [`source_manifest.json`](provenance/source_manifest.json) records source archive and file hashes.

The original `multi.csv`, `side.csv`, and `adaptive.csv` contain 6, 6 and 9 rows, respectively. Exactly three single-object/top-control rows match in all columns except experiment and variant; their payloads are stored only once. This deduplicates stored outcomes, not proof that two separately executed runs were literally the same run. The original three CSV byte streams can be reconstructed and checked against their recorded SHA-256 hashes. The archived summary is replaced by recomputed summaries. Earlier raw side-grasp data are referenced in `../side_grasp/paired_trials.csv`, not duplicated. No previous experiment data are modified. The complete uploaded archive remains the source for nonselected images.

Source checkout `c16fbde529c0557335a2b0280ad9a6288d4b4c1f`; the adaptive script SHA-256 is `36cea21782203be2e79cbb72406e99846efcc711af36e84dc57fe05e770f6dce` (matches the archived metadata and the script in GitHub at packaging). The code was provided as an overlay on the recorded checkout. Python 3.13.18, PyBullet 3.2.7 and Ultralytics 8.4.224; full versions are in metadata. The archive timestamp 2026-12-10 04:01 UTC corresponds to December 9 at 23:01 in Toronto.

## 7. Reproduce the analysis

From the repository root, after installing the previous results package:

```bash
python -m pip install pandas numpy matplotlib
python evaluation/adaptive_manipulation/reproduce_analysis.py
```

The script reconstructs and verifies source CSV hashes, matches the old side-grasp scenes, and regenerates the seven tables and five figures without rerunning physics. For actual simulation commands, see [ADAPTIVE_MANIPULATION.md](../../ADAPTIVE_MANIPULATION.md) and `MIE1075_Adaptive_Manipulation.ipynb`. Use fresh output directories. This package records the December 9 run; it does not change the algorithms, model weights or earlier experiments and does not itself execute new robot trials.
