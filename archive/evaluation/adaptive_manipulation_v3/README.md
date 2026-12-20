# Adaptive manipulation V3 — expanded evaluation

MIE1075 · Group 9 · Recorded Colab experiments, December 2026

## Executive summary

V3 adds planning-time automatic selection between top and side grasps to the verified V2 manipulation framework. The complete exported run contains **162 expanded condition executions and 18 smoke executions**, with all eight planned batches complete. In the expanded evaluation, automatic selection recovered 14 of the 54 matched top-versus-automatic cases without an observed regression in a previously successful top case. All nine restricted box scenarios completed the physical push-to-grasp loop. These are descriptive results for controlled simulation scenes, not a hardware reliability estimate.

## 1. Experimental design and counting

| Cohort | Seeds | Scene groups | Conditions | Executions |
| --- | --- | ---: | ---: | ---: |
| Smoke grasp | 1076 | 3 | 5 | 15 |
| Smoke adaptive | 1076 | 1 | 3 | 3 |
| Expanded grasp | 1077, 1078, 1079 | 27 | 5 | 135 |
| Expanded adaptive | 1077, 1078, 1079 | 9 | 3 | 27 |

Each grasp scene has a fixed-top, fixed-side, automatic single-object and fixed-top/automatic multi-object condition. The multi-object variants add two static distractors. Within a comparison, the target initial pose and camera seed match; the two blocked adaptive conditions share their restricted arrangement. The clear condition uses a more distant distractor. Automatic selection first searches top candidates, then side candidates only if top planning is infeasible. Only one selected grasp plan is physically executed; an execution failure is not retried as a success. In adaptive box cases, the 18 mm clearance guard may trigger one collision-screened push, a fresh RGB-D observation and renewed top/side planning. Direct-only controls cannot push. Success is full task completion according to the recorded controller checks, not simply detection, plan acceptance or contact.

All 180 condition IDs (experiment, seed, trial, object, variant) are unique. Variants sharing a target scene are intentionally retained as separate experimental conditions. Smoke and expanded results are reported separately. The 162 expanded executions share scene groups; the 27 grasp and nine adaptive groups may also share target configurations. Seeds 1077 and 1078 appeared in earlier main evaluation; seed 1079 is new relative to that cohort. No V3 execution is added to the 120-trial original pipeline result (112/120). The V1 and V2 results remain in their own directories.

## 2. Grasp strategy comparison

| Strategy | Successful / total | Success rate | Mean final XY error (successful cases) |
| --- | ---: | ---: | ---: |
| Single fixed top | 18/27 | 66.7% | 0.478 cm |
| Single fixed side | 16/27 | 59.3% | 0.888 cm |
| Single automatic | **26/27** | **96.3%** | 0.621 cm |
| Multi fixed top | 17/27 | 63.0% | 0.357 cm |
| Multi automatic | **23/27** | **85.2%** | 0.570 cm |

![Expanded grasp strategy success](analysis/grasp_success.png)

| Object | Single top | Single side | Single auto | Multi top | Multi auto |
| --- | ---: | ---: | ---: | ---: | ---: |
| Cup | 9/9 | 5/9 | 9/9 | 9/9 | 9/9 |
| Bottle | 0/9 | 9/9 | 8/9 | 0/9 | 6/9 |
| Box | 9/9 | 2/9 | 9/9 | 8/9 | 8/9 |

![Grasp strategy by object](analysis/grasp_by_object.png)

| Matched comparison | Pairs | Recovered (top failed, auto succeeded) | Regressed (top succeeded, auto failed) | Change in success rate |
| --- | ---: | ---: | ---: | ---: |
| Single top vs auto | 27 | 8 | 0 | +29.6 percentage points |
| Multi top vs auto | 27 | 6 | 0 | +22.2 percentage points |

All 54 expanded pairs match on seed, trial, object, initial XY position, yaw and camera seed. Automatic selection used top for cups and boxes and selected side for bottles in these tests. This behavior follows the feasibility checks; it is not a hard-coded per-class policy. The bottle result supports using an alternative grasp direction when top planning fails. However, the fixed side single-object bottle condition succeeded 9/9 whereas automatic succeeded 8/9. Planning history may influence execution; no causal mechanism is established. In addition, fixed-top failures here reflect the V3 feasibility-screened control, not the historical original batch pipeline. That earlier pipeline succeeded in all 40 bottle trials. The comparisons are therefore within V3, not claims of superiority over the earlier pipeline. Successful-only placement error changes with the mix of successful scenes and should not be interpreted as a paired precision improvement.

The recorded target-correct flag is true for 27/27 single-auto and 26/27 multi-auto executions; the remaining multi-auto case has IoU below 0.5. See the [paired comparisons](analysis/matched_top_vs_auto.csv), [by-object results](analysis/by_object.csv) and [by-seed results](analysis/by_seed.csv).

## 3. Closed-loop pushing

| Adaptive condition | Full task successes | Interpretation |
| --- | ---: | --- |
| Clear scene | 9/9 | Direct grasp completed |
| Blocked direct-only | 0/9 | Nine guard rejections, no physical push or attempted direct grasp |
| Blocked adaptive | **9/9** | Physical push, re-detection, grasp and placement completed |

![Adaptive policy outcomes](analysis/adaptive_success.png)

In all nine blocked adaptive cases, the record contains `push -> grasp`, verified pushing, fresh visual re-detection, lift, transport, release and success. No distractor or robot-table contact was recorded in these nine cases. The blocked control can log a recommended push decision, but the policy forbids executing it; the `push_selected` field in the general analysis counts the recommended decision, not physical action. The mean estimated clearance increased from **6.68 mm to 42.07 mm** (approximately 6.3 times), exceeding the 18 mm guard in every case. Mean push target error was 0.600 cm and mean final placement error was 0.350 cm. All nine used +X (0 degrees) and a 90-degree wrist orientation. The expanded result validates the controlled box setup, not arbitrary push directions or clutter configurations.

![Clearance before and after pushing](analysis/push_clearance.png)

The [per-trial clearance and error data](analysis/push_clearance_trials.csv) are retained. V1 completed 0/3 and V2 completed 3/3 on their earlier matched repair scenes; V3 9/9 is a separate expanded cohort, not a matched V1/V3 comparison. The V3 seed-1076 smoke case also completed, but is excluded from these nine expanded cases.

## 4. Failure analysis and limitations

There are five failures among the 54 expanded automatic grasp executions: one bottle slip during lift, three bottle placement-stage IK failures, and one box transport abort due to distractor contact. One of the bottle placement failures also has target IoU below 0.5. These observations do not isolate the causal mechanism. The main remaining engineering priorities are stable grip retention, feasible carry/placement configurations, and collision-aware motion through clutter.

![Remaining automatic grasp failures](analysis/automatic_failures.png)

See [compact automatic failure records](analysis/automatic_failures.csv) and [all failure rows](analysis/failures.csv), including intentionally rejected controls. The broader study uses known rigid objects, synthetic RGB-D observations, a simulated robot, static distractors, geometric feasibility checks and simulator-state measurements. It does not validate unknown object classes, real-world perception or hardware, unrestricted 6D pose recovery, continuous collision-free planning, or a learned action-selection model. RRT approach/carry, box yaw estimation and the exploratory lift classifier are separate historical experiments, not all part of the V3 control loop.

## 5. Data and reproducibility

The eight CSVs at this directory's root are byte-for-byte copies of the Colab export. The original `experiment_plan.json` and `run_metadata.json` are also preserved. `analysis/` contains regenerated summary tables, comparisons, coverage, failures and figures. The concatenated `all_observed.csv` is omitted from this package because it can be regenerated from the raw files. The 37 smoke screenshots are stored once per distinct SHA-256 (23 images); `image_manifest.csv` maps every original path to its stored copy. Images are illustrative simulation frames, not additional trial observations. `source_manifest.json` records archive, original raw/derived file hashes and analysis version.

Run from the repository root (no physics rerun):

```bash
python -m pip install pandas numpy matplotlib
python mie1075_v3_analysis.py evaluation/adaptive_manipulation_v3
python evaluation/adaptive_manipulation_v3/reproduce_extra.py
```

The first command for analysis regenerates `all_observed.csv` as well as the main tables and charts. Physical reproduction uses [V3 methods](../../ADAPTIVE_MANIPULATION_V3.md) and `MIE1075_Adaptive_Manipulation_V3.ipynb` with fresh output paths. The source checkout recorded by Colab is `bffb4a164f2444e237b8329441180feee268e98c`. Source overlays are identified by SHA-256 in `run_metadata.json`; the archived V3 and V2 files and saved weights matched those hashes. The currently committed V3 script Git blob matches the tested source. This results update regenerates analysis, not the physical simulation, and changes no algorithms or weights.
