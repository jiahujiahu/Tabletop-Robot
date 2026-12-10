# Adaptive Manipulation V3 — automatic grasp selection and expanded validation

## Purpose and status

V3 uses the exact V2 source and detector recorded in the successful December 9, 2026 Colab run. The earlier V2 result is not evidence that V3 succeeds; the later [recorded V3 evaluation](evaluation/adaptive_manipulation_v3/README.md) independently documents its measured outcomes. V3 adds planning-time selection; it does not modify the detector, motion planner, finger-contact verification, collision monitor, push primitive, or placement tolerance. V3's controller follows V2's scene and execution workflow. The original 120 main trials, V1 and V2 results remain unchanged.

## Policy

1. Detect the requested class and localize it with RGB-D. In controlled multi-object scenes, all expected distractor classes must be detected.
2. For automatic variants, test top candidates with the existing V2 planner. If none passes, test side candidates. Log the candidate counts and rejection diagnostics for each mode. Execute the first feasible plan only. No physical retry after an execution failure is counted as a success.
3. In the adaptive box conditions, retain V2's 18 mm clearance guard: if the gap is too small, do not plan a direct grasp. A push is allowed only in adaptive conditions, using V2's direction/path checks and physical verification. The blocked direct-only control never pushes.
4. After one verified push, obtain a fresh observation and run top/side selection again, subject to the same clearance guard. Do not reconstruct the scene. If no plan passes or the gap is still insufficient, stop.
5. Preserve actual execution, contact, lifting and placement verification. A selected plan is not a successful grasp. This is a geometric policy with AI perception, not a trained action-selection model.

The top-priority rule is a conservative design choice, not an optimized ranking. In ordinary single/multi-object tests, the policy attempts top/side but does not push. Pushing is limited to the controlled box scenarios. The robot uses known simulator geometry for contact previews and collision screening; sampled path checks do not prove collision-free continuous motion, nor guarantee real-world safety.

## Default test design

| Cohort | Seeds | Trials per class per seed | Scene groups | Executions |
| --- | --- | ---: | ---: | ---: |
| Smoke grasp | 1076 | 1 | 3 | 15 |
| Smoke adaptive | 1076 | 1 (box only) | 1 | 3 |
| Expanded grasp | 1077, 1078, 1079 | 3 | 27 | 135 |
| Expanded adaptive | 1077, 1078, 1079 | 3 (box only) | 9 | 27 |

Grasp conditions: `single_top`, `single_side`, `single_auto`, `multi_top`, `multi_auto`. Each condition is applied to each scene's target pose/camera seed. Multi conditions add two static distractors. Adaptive conditions: `adaptive_clear`, `blocked_direct_only`, `adaptive_blocked`. The two blocked conditions share the same restricted arrangement; clear uses a more distant distractor. Each adaptive case is a controlled upright box scene, with the same V2 scene adjustments. There are 162 planned expanded executions (180 including smoke), **not 162 independent scenes**. The 27 grasp and nine adaptive scene groups share generator seeds; do not pool them as independent cases or add them to the original 120 trials. Seeds 1077 and 1078 overlap earlier baseline evaluations; seed 1079 is new relative to the prior main evaluation. The expanded cohort is separate from the V2 seed 1076 repair cases, not a formal unseen-object test.

Primary comparisons are fixed top vs automatic on the same single/multi scene. Also report fixed side performance, actual selected mode, recovered cases, regressions, successful fallback rate, target recognition, distractor contact and successful-only placement error. For adaptive tests report the selected push, verified physical push, re-detection and completed full task separately. Keep failures and incomplete runs; do not selectively remove them. A larger simulation sample does not establish physical robot reliability.

## Run in Colab

Open `MIE1075_Adaptive_Manipulation_V3.ipynb`, run setup and upload `MIE1075-Adaptive-Manipulation-V3.zip`. It reuses `/content/Tabletop-Robot-extensions` if available, verifies dependency blob hashes and the V2 source/weight SHA-256, and creates a new output directory. If V2 is absent, the exact verified V2 source in `verified_v2/` is installed in the checkout; an existing mismatched V2 is not overwritten. Run smoke and inspect the results first. Run the expanded cells one at a time; each seed/experiment writes a separate CSV. The notebook preserves partial runs when restarting a job and skips already recorded files with the expected row count; the final coverage analysis verifies keys and flags invalid/incomplete jobs. No expanded images by default, to avoid unnecessary disk usage. Smoke images are retained.

Manual commands (from repo root, choose fresh outputs):

```bash
python test_mie1075_adaptive_v3.py
python mie1075_adaptive_manipulation_v3.py --experiment grasp --seeds 1076 --trials 1 --images --out outputs/v3_smoke_grasp.csv
python mie1075_adaptive_manipulation_v3.py --experiment adaptive --seeds 1076 --trials 1 --images --out outputs/v3_smoke_adaptive.csv
python mie1075_adaptive_manipulation_v3.py --experiment grasp --seeds 1077 1078 1079 --trials 3 --out outputs/v3_expanded_grasp.csv
python mie1075_adaptive_manipulation_v3.py --experiment adaptive --seeds 1077 1078 1079 --trials 3 --out outputs/v3_expanded_adaptive.csv
```

Use the notebook rather than manual commands if you want its manifest-based automatic analysis. The analysis produces coverage, observed outcomes, group summaries, paired comparisons, failure details and charts from completed jobs. The notebook packages the current output directory only. The planning diagnostics contain each mode's count, feasibility and rejection details; `fallback_used` indicates a side plan selected after top was rejected, not physical success.

## Authoring checks

13 pure and mocked V3 tests passed locally, including top-first selection, side fallback, fixed controls, clearance rejection, no retry after execution failure, push/re-detect with one scene, and scene/variant counts. Python and notebook syntax checks passed. These tests are not physical simulation. PyBullet and Ultralytics are not installed in the authoring environment. Subsequent Colab validation completed all 180 planned condition executions, including 162 expanded executions. See the [recorded results](evaluation/adaptive_manipulation_v3/README.md) for measured success rates, failure cases, and provenance. The authoring checks themselves did not run physics.
