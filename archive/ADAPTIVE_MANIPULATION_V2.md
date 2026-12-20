# MIE1075 — Adaptive Manipulation V2 repair

Additive simulation-only follow-up to `mie1075_adaptive_manipulation.py`. The original batch, extension and adaptive V1 source, YOLO checkpoint and all recorded results remain unchanged. This is a candidate repair, not a validated improvement in physical outcomes.

## Observed V1 failures

The source archive `adaptive_20261210_040136_623924.zip` contains the following measured cases:

| Case | Observed result | V2 changes |
| --- | --- | --- |
| Blocked adaptive box (3 scenes) | 0/3 complete; all aborted on distractor contact during push, after target contact | Check multiple stroke directions and wrist yaws; plan with closed-hand collision geometry; check joint-space samples and a predicted moving box proxy; monitor every real physics step; log contact source, link and position |
| Cup and bottle side (1 each) | Approach passed; both had zero finger contacts | Search five axial offsets, three heights, six azimuths and two wrist rolls; require kinematic proximity of both fingers before executing; log actual contacts and openings |
| Bottle top (single and multi) | No feasible grasp candidate | Preserve first top candidate, then try lower pre-grasp waypoints, free orientation at the high waypoint, alternate wrist yaws and grasp heights; preview both fingers |
| Box side (1) | Completed, 0.424 cm placement error | Retain the same first candidate, use denser motion screening; retest, do not assume it is unaffected |

The precise source of the V1 distractor contact is unknown: V1 did not log robot versus target or a link ID. Candidate rejection is also not a confirmed diagnosis of bottle IK failure. V2 records more information rather than removing safety checks.

## Methods

### Contact-aware grasp candidates

For upright cylinders the side TCP is tested at signed offsets of 0, 10, -8, 18 and 25 mm from the estimated centre, with three height offsets. There are at most 180 candidates (5 × 3 × 6 × 2), and search stops on the first accepted candidate. The first box-side candidate is unchanged. Top-grasp search tries up to 25 configurations including the original first, alternate wrist yaw, different approach heights, and a free-orientation initial waypoint. All final grasp poses still have a specified orientation.

IK is verified with forward kinematics, joint limits and sampled robot/table, robot/distractor and robot/target collision checks. A saved-state kinematic sweep from 40 mm to zero joint opening checks whether each finger's collision geometry can approach within 1.5 mm of the actual simulated target. The two finger minima may occur at different openings. This is only a feasibility screen; it uses simulator collision geometry and does not establish stable opposing contacts, contact force, or real-world perception-only grasping. State is restored before actual execution. The actual motor-driven grasp still requires both physical finger contacts and lift, carry and release verification. There is no top-grasp fallback in a side trial.

### Pushing

The policy keeps the same clearance threshold (18 mm), controlled upright box scenes, 8 cm target stroke and one-push limit. It prefers the prior +X direction if geometrically feasible, then ranks alternatives by expected clearance. Up to ten planar directions and four wrist yaws are considered. A direction is rejected if the box centreline violates the workspace/clearance rule or its endpoint is not expected to provide enough grasp clearance. With the actual gripper closed, IK and sampled collision checking validate the approach and 13 stroke waypoints. For stroke samples, a saved-state rigid-box proxy follows an approximate translation after the nominal first 5 cm of tool motion. Only hand/finger contact with the target (links 8, 9, 10) is permitted in the stroke; robot/distractor and target/distractor contacts are forbidden. The proxy is not a prediction of contact dynamics. It is restored before actual motor execution, never used to teleport the actual pushed object. The retreat and camera return are checked separately online. During actual motion, obstacle and table contacts are checked every physics step and cause an abort. The actual displacement is projected onto the chosen direction, rather than assuming +X. The original physical success requirements remain: contact, at least 4 cm progress, final error below 4 cm, tabletop contact and no remaining robot contact. Only then does the system take a fresh RGB-D image, verify at least 3.5 cm perceived progress, replan and attempt grasping in the same scene.

The extension remains simulator-assisted, with known rigid shapes, known distractor identities and collision body IDs, simulated held-object pose for adaptive release, and sampled rather than continuous collision checking. It does not prove full self-collision avoidance, general pushing, or hardware safety. It uses YOLO perception and geometric decisions, not a trained action policy.

## Run the same matched scenes

Open `MIE1075_Adaptive_Manipulation_V2.ipynb` in Colab. The setup reuses the existing repository, verifies the four dependency Git blobs, installs missing packages only, and creates a fresh timestamped output directory. Upload the V2 ZIP in the setup cell if the V2 files are absent. Run cells individually. No training is needed.

From a repository root in a working environment:

```bash
python test_mie1075_adaptive_v2.py
mkdir -p outputs/adaptive_v2
# 9 records: the same three box scenes and three policy conditions as V1
python mie1075_adaptive_manipulation_v2.py --experiment adaptive --objects box --seeds 1076 --trials 3 --images --out outputs/adaptive_v2/adaptive.csv
# 6 records: same top/side scenes, including the previous successful box side
python mie1075_adaptive_manipulation_v2.py --experiment side --seeds 1076 --trials 1 --images --out outputs/adaptive_v2/side.csv
# 6 records: same single/multi scenes
python mie1075_adaptive_manipulation_v2.py --experiment multi --seeds 1076 --trials 1 --images --out outputs/adaptive_v2/multi.csv
```

Choose a fresh directory for every rerun; CSV output files are never overwritten. Larger searches may take longer than V1; first run the matched small tests. The `scenes(seed,10)` sequence is preserved. Do not pool repeated variants, V1 and V2 rows or smoke cases with the original 120 main trials. Compare only matching scene and variant keys. Changes are bundled, not a single-variable ablation.

### New diagnostic CSV columns

- `algorithm_version`, `grasp_plan_rejections`, `candidate_count`, `grasp_axial_offset_m`, `grasp_height_offset_m`: identify accepted/rejected grasp plans.
- `preview_finger_distances_m`: minimum predicted distances for finger links 9 and 10 (JSON list; null means no close point within query radius). Not actual contacts.
- `actual_finger_contacts`, `actual_finger_openings_m`, `actual_finger_distances_m`: after physical closure. `grasp_contacts` and `lifted` still determine actual progress.
- `push_candidate_count`, `push_plan_rejections`, `push_direction_deg`, `push_wrist_deg`: push search diagnostics; an accepted plan is not a successful push.
- `push_dx_m`, `push_dy_m`, `push_displacement_m` (direction-projected progress), `visual_push_projection_m`, `push_success`, `redetected`, `decision_trace`, `success`: separate actual push success, visual feedback and full-task success. `visual_push_dx_m` is preserved for compatibility.
- `contact_detail`: source robot/target, link ID, position and collision stage for the first detected prohibited contact. A blank field is not proof of continuous collision freedom.
- `stage` and `error`: preserve failed attempts, including conservative plan rejection. No result is fabricated or relabeled successful.

## Validation at delivery

The V1 source SHA-256 matches the recorded runtime metadata (`36cea21782203be2e79cbb72406e99846efcc711af36e84dc57fe05e770f6dce`). Four dependency source blobs match the previous run: batch `cb0ab4aebb45837ff90cf773dfec093d9cc26e09`, dataset `83b9e26a3496eca9012ac238926ad610f74801e3`, extended trials `e6f247e0f27e876fc69d21ae4cfbfcffec81e508`, perception/push `711ea8a8632ee7fb9bb81be3a990aa4676f62301`.

Python syntax checked. Ten geometry and mocked-control tests pass using SciPy quaternion math and mocked simulator calls in the authoring environment. PyBullet and Ultralytics were unavailable, and dependency installation failed. No new physical simulation, IK execution, YOLO inference or successful grasp/push is verified here. The real results must come from the Colab runner. Preserve V1 failure data even if V2 improves.
