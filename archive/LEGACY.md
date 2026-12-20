# MIE1075 — Household Object Fetching Robot

University of Toronto · Group 9 · Final project

A simulated Franka Panda robotic arm fetches a user-selected cup, bottle or box and places it in a designated tabletop area. The system combines a trained YOLO detector with RGB-D localization, geometric grasp selection, inverse kinematics and joint position control in PyBullet.

## System overview

```mermaid
flowchart LR
    A[User selects object] --> B[RGB image and YOLO]
    B --> C[Depth and camera unprojection]
    C --> D[Geometry-based top grasp]
    D --> E[IK and joint control]
    E --> F[Lift and transport]
    F --> G[Adaptive release and verification]
    C -. separate experiment .-> H[Top/side pre-grasp IK and RRT]
```

The original batch pipeline uses IK and joint interpolation; its pre-grasp RRT experiment is separate. Additional experimental prototypes now demonstrate executed RRT approach/carry and straight-line box pushing. An exploratory lift-success classifier was trained but is not deployed. A later adaptive manipulation prototype also demonstrates multi-object target selection, revised side grasp and geometric grasp-or-push selection. The initial V1 blocked push-to-grasp cases did not complete; the V2 repair subsequently completed all three matched restricted box tasks and all three tested side grasps. V3 adds automatic top-or-side planning and expanded evaluation, including completed closed-loop push-to-grasp tasks. See [extended evaluation](evaluation/README.md), [V1](evaluation/adaptive_manipulation/README.md), [V2](evaluation/adaptive_manipulation_v2/README.md) and [V3 results](evaluation/adaptive_manipulation_v3/README.md) for measured outcomes and limitations.

## Repository guide

| File | Purpose |
| --- | --- |
| `MIE1075_Quickstart.ipynb` | Unified entry point: run the existing trained model, demos, batch and planning experiments in Colab |
| `MIE1075v2.ipynb` | Final training and manipulation notebook |
| `MIE1075.ipynb` | Earlier notebook, retained for project history |
| `mie1075_make_dataset.py` | Synthetic dataset, camera rendering and world-coordinate unprojection |
| `mie1075_batch_trials.py` | End-to-end pick-and-place and batch evaluation |
| `mie1075_live_demo.py` | Interactive desktop GUI and headless GIF rendering |
| `mie1075_grasp_planning.py` | Separate top/side pre-grasp reachability and RRT experiment |
| `demos/` | Three recorded, successful Colab simulation GIFs |
| `MIE1075_Extended_Evaluation.ipynb` | Experimental extension runner |
| `EXTENSIONS.md` | Extension methods and commands |
| `evaluation/` | Recorded additional experiments, reproducible tables, figures and analysis |
| `mie1075_adaptive_manipulation.py` | Multi-object, revised side grasp and adaptive manipulation experiments |
| `MIE1075_Adaptive_Manipulation.ipynb` | Adaptive manipulation Colab runner |
| `ADAPTIVE_MANIPULATION.md` | Adaptive experiment methods and commands |
| `evaluation/adaptive_manipulation/` | Recorded adaptive follow-up, deduplicated data, matched comparisons and figures |
| `mie1075_adaptive_manipulation_v2.py` | Contact-aware grasp search and collision-screened push-to-grasp repair |
| `test_mie1075_adaptive_v2.py` | V2 geometry and control logic tests |
| `MIE1075_Adaptive_Manipulation_V2.ipynb` | V2 Colab runner |
| `ADAPTIVE_MANIPULATION_V2.md` | V2 methods and reproduction commands |
| `evaluation/adaptive_manipulation_v2/` | V2 recorded outcomes, matched comparisons, figures and provenance |
| `mie1075_adaptive_manipulation_v3.py` | Automatic top-or-side selection and adaptive pushing |
| `test_mie1075_adaptive_v3.py` | V3 policy and control-flow tests |
| `mie1075_v3_analysis.py` | Manifest-based coverage and paired analysis |
| `MIE1075_Adaptive_Manipulation_V3.ipynb` | V3 smoke and expanded evaluation runner |
| `ADAPTIVE_MANIPULATION_V3.md` | V3 policy, test design and reproduction commands |
| `evaluation/adaptive_manipulation_v3/` | Final V3 recorded results, figures and provenance |
| `mie1075_final_results.csv` | Original 30-trial results; do not overwrite |
| `mie1075_results/detect/weights/best.pt` | Trained detector checkpoint |
| `requirements.txt` | General Python dependencies |
| `environment.yml` | Historical macOS environment export; imports passed, inference failed |
| `docs/Project Proposal.pdf` | Original project proposal |

The four Python scripts must remain together in the repository root. Run the commands below from that directory. Generated outputs are placed in `outputs/` to keep the source tree clean.

## Quick start (Google Colab)

[Open the Quickstart notebook in Colab](https://colab.research.google.com/github/jiahujiahu/Tabletop-Robot/blob/main/MIE1075_Quickstart.ipynb). The notebook clones the repository, installs dependencies, verifies the checkpoint, checks model inference, generates GIFs and optionally repeats the experiments. A CPU runtime is sufficient in principle for inference; GPU is optional. The three object demos were successfully run in Google Colab (Python 3.13, PyBullet 3.2.7, Ultralytics 8.4.224). The consolidated notebook includes the recorded results and a reproduction workflow; the revised notebook and its optional batch/planning cells have not been run end-to-end as a unit.

No training is required to use the saved checkpoint.

## Local setup

```bash
git clone https://github.com/jiahujiahu/Tabletop-Robot.git
cd Tabletop-Robot
python -m venv .venv
source .venv/bin/activate  # macOS/Linux
# Windows PowerShell: .venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
```

Python 3.11 is a suggested starting point. PyBullet wheel availability and compatible PyTorch builds depend on OS and architecture. On Apple Silicon, prefer a native ARM64 Python environment rather than an Intel environment under Rosetta. The commands above are generic setup instructions, not a validated cross-platform lockfile.

Check imports, then check an actual inference (imports alone are insufficient):

```bash
python -c "import numpy, cv2, pybullet, torch, ultralytics; print('Imports OK')"
python -m pip check
python -X faulthandler -c "from ultralytics import YOLO; from PIL import Image; m=YOLO('mie1075_results/detect/weights/best.pt'); m.predict(Image.new('RGB',(640,480)),imgsz=320,device='cpu'); print('Inference OK')"
```

## Verified Colab demonstrations

The following GIFs were extracted directly from an executed Colab notebook. Each run used the saved model and the existing demo script with the default scene (seed 2026, trial 1). All three returned `Success: True` and `stage: complete`; final XY errors were below the 4 cm tolerance. These are replays of existing evaluation scenes, not three additional independent evaluation trials.

| Object | Status | Final XY error | Animation |
| --- | --- | ---: | --- |
| Box | Success / complete | 0.29 cm | [GIF](demos/box_demo.gif) |
| Cup | Success / complete | 0.59 cm | [GIF](demos/cup_demo.gif) |
| Bottle | Success / complete | 1.63 cm | [GIF](demos/bottle_demo.gif) |

| Box | Cup | Bottle |
| --- | --- | --- |
| ![Box simulation](demos/box_demo.gif) | ![Cup simulation](demos/cup_demo.gif) | ![Bottle simulation](demos/bottle_demo.gif) |

The GIFs are recorded visualizations generated by the simulator, not live GUI recordings. See the Quickstart notebook for reproduction instructions and the original run's output excerpt. The successful Colab runs do not resolve the macOS PyTorch crash or independently validate the optional RRT and batch reproduction workflows.

## Demonstration

### Headless GIF

```bash
python mie1075_live_demo.py --object box --gif outputs/box_demo.gif
python mie1075_live_demo.py --object cup --gif outputs/cup_demo.gif
python mie1075_live_demo.py --object bottle --gif outputs/bottle_demo.gif
```

These runs replay the specified batch scene (default seed 2026, trial 1). Use `--trial 1` through `--trial 10` to choose a scene. GIFs are rendered after simulation and are not live GUI operation. Check the printed success status and final XY error before using a GIF in the presentation.

### Desktop GUI

```bash
python mie1075_live_demo.py --gui --speed 4
```

Choose `cup`, `bottle`, or `box` at the prompt; add `--object box` to bypass it. Use `--speed 1` for nominal simulation playback speed. Press Enter at the end to close the GUI. The GUI requires a working desktop graphics environment; use a GIF as a backup.

### Model path

The scripts discover the trained checkpoint under `mie1075_results/detect/weights/best.pt` when run from the repository root. To override it, add `--weights /path/to/best.pt`.

## Reproduce the original batch experiment

```bash
python mie1075_batch_trials.py --objects cup bottle box --trials 10 --seed 2026 --out outputs/reproduced_results.csv
```

Use `--objects box --trials 1` for a quick smoke test. The explicit output path avoids the original script's Colab-specific default `/content/mie1075_batch_results.csv`. Never use `mie1075_final_results.csv` as the output path.

The recorded experiment contains 10 scenes per object with varied object positions, orientations and camera parameters. Successful trials complete detection, grasping, lifting and transport, then place the object on the tabletop with final horizontal error below 4 cm and no remaining robot-object contact.

### Recorded results

| Object | Success | Rate | Mean final XY error (successful trials) |
| --- | ---: | ---: | ---: |
| Cup | 9/10 | 90% | 0.564 cm |
| Bottle | 10/10 | 100% | 1.726 cm |
| Box | 10/10 | 100% | 0.540 cm |
| Overall | 29/30 | 96.7% | 0.957 cm |

Values are calculated from the repository's original CSV. The cup failure occurred during lifting. The detector results reported in the final report on 27 synthetic test images are precision 0.993, recall 1.000, mAP50 0.995 and mAP50–95 0.915. These results describe the tested simulation, not real-world reliability or guaranteed reproduction on every machine.

## Extended experimental results

The original 30-trial results are preserved above. The same original batch pipeline was evaluated on 90 additional scenes under seeds 1076, 1077 and 1078. Combined, **112 of 120 trials succeeded (93.3%)**, with a mean final horizontal error of 1.030 cm among successful trials. This extends evaluation within the original simulation distribution.

| Object | Combined successes | Success rate | Mean final XY error (successful trials) |
| --- | ---: | ---: | ---: |
| Cup | 34/40 | 85% | 0.553 cm |
| Bottle | 40/40 | 100% | 1.668 cm |
| Box | 38/40 | 95% | 0.784 cm |
| Overall | 112/120 | 93.3% | 1.030 cm |

![Combined success by object](evaluation/figures/robustness_by_object.png)

| Separate experiment | Recorded outcome |
| --- | --- |
| Box localization ablation | 1.977 to 0.115 cm mean localization error (94.2% reduction; three matched scenes) |
| Adaptive release ablation | Mean clearance nearer the 12 mm target; unchanged success counts |
| Upright box orientation | Mean symmetry-aware yaw error 1.35 degrees (three scenes) |
| Box pushing | 3/3 successful; mean final XY error 0.719 cm |
| RRT approach/carry execution | 3/3 successful; matched IK control also 3/3 |
| Top vs. side grasp | 83/90 vs. 0/90; all side failures at IK approach |
| Conditional lift-success classifier | 66.7% held-out accuracy vs. 96.7% majority baseline; not deployed |

![Paired localization ablation](evaluation/figures/ablation_localization.png)

The variant, smoke and pushing runs are **not** added to the 120-trial main evaluation. The extended results are preliminary: the pushing and RRT tests have three cases each, the ablation has six independent scenes, and the side-grasp and learning results expose important limitations. See the [full experimental report, data and figures](evaluation/README.md), [runtime metadata](evaluation/provenance/run_metadata.json) and [analysis script](evaluation/reproduce_analysis.py).

## Adaptive manipulation follow-up (December 9, 2026)

The follow-up evaluates matched single/multi-object conditions, revised side grasp and a geometric grasp-or-push policy. It does **not** change or increase the 120-trial main evaluation. The archive contains 21 condition records with 18 distinct outcome payloads; the shared single-object/top-control records are stored once with their original condition mappings.

| Test | Recorded result |
| --- | --- |
| Multi-object target selection | 3/3 correct targets; three detections per scene |
| Multi-object fetching | 2/3 completed; single-object control also 2/3; no recorded distractor contact in multi-object cases |
| Side-grasp approach, matched scenes | Legacy 0/3 vs. revised 3/3 |
| Side-grasp full task, matched scenes | Legacy 0/3 vs. revised 1/3; box placement error 0.424 cm |
| Adaptive clear | 3/3 successful direct grasps |
| Blocked direct-only | 3/3 rejected by feasibility guard (no physical grasp) |
| Adaptive blocked | 3/3 selected push; 0/3 completed; all aborted on distractor contact before re-detection |

![Matched side-grasp revision](evaluation/adaptive_manipulation/figures/side_grasp_before_after.png)

![Multi-object comparison](evaluation/adaptive_manipulation/figures/multi_object_comparison.png)

![Adaptive policy outcomes](evaluation/adaptive_manipulation/figures/adaptive_policy_outcomes.png)

The revised side-grasp approach passed all three tested scenes, but cup and bottle failed finger contact verification. The bottle also failed the new top-grasp feasibility check in both single- and multi-object scenes. The V1 adaptive policy selected both actions, but its restricted push-to-grasp loop did not complete. See the V2 follow-up below for the subsequent repair. The old 0/90 side-grasp result is retained; the before/after figure uses only the three matched scenes and is not a single-variable ablation. Results are preliminary. See the [full adaptive evaluation](evaluation/adaptive_manipulation/README.md), [summary CSV](evaluation/adaptive_manipulation/tables/experiment_summary.csv), and [runtime metadata](evaluation/adaptive_manipulation/provenance/run_metadata.json).

To regenerate the recorded adaptive analysis (no physics rerun):

```bash
python -m pip install pandas numpy matplotlib
python evaluation/adaptive_manipulation/reproduce_analysis.py
```

## Adaptive manipulation V2 — matched repair evaluation

V2 introduces contact-aware grasp candidate search and collision-screened pushing with fresh RGB-D feedback. The recorded Colab follow-up includes 21 condition records (18 distinct result payloads), matched to V1; these are not added to the original 120 trials.

| Test | V1 | V2 |
| --- | ---: | ---: |
| Restricted push-to-grasp | 0/3 | **3/3** |
| Side grasp | 1/3 | **3/3** |
| Clear adaptive direct grasp | 3/3 | 3/3 |
| Multi-object fetching | 2/3 | 2/3 |
| Blocked direct-only (guard rejection) | 0/3 | 0/3 |

![Matched push-to-grasp outcomes](evaluation/adaptive_manipulation_v2/figures/push_to_grasp_before_after.png)

![Matched side-grasp versions](evaluation/adaptive_manipulation_v2/figures/side_grasp_versions.png)

All three restricted V2 box trials completed physical pushing, fresh visual detection, grasping and placement without recorded distractor contact. Mean estimated grasp clearance increased from 8.870 to 43.156 mm; mean final placement error was 0.363 cm. All three side-grasp cases had two physical finger contacts and completed placement (mean error 0.189 cm). The bottle still failed top-grasp planning in the matched single/multi-object cases; automatic top/side fallback is evaluated in the V3 follow-up below. These are small controlled simulation tests, not a general robustness or continuous collision-free guarantee.

See the [V2 experimental report](evaluation/adaptive_manipulation_v2/README.md), [summary CSV](evaluation/adaptive_manipulation_v2/tables/experiment_summary.csv), [failure details](evaluation/adaptive_manipulation_v2/tables/failure_details.csv) and [V2 methods](ADAPTIVE_MANIPULATION_V2.md). [Open the V2 notebook in Colab](https://colab.research.google.com/github/jiahujiahu/Tabletop-Robot/blob/main/MIE1075_Adaptive_Manipulation_V2.ipynb) after the files are committed. To rebuild recorded tables and figures without rerunning physics:

```bash
python -m pip install pandas numpy matplotlib
python evaluation/adaptive_manipulation_v2/reproduce_analysis.py
```

## Adaptive manipulation V3 — expanded evaluation

V3 automatically selects the first feasible top or side grasp plan, and retains V2's closed-loop pushing for restricted box scenes. All **162 expanded executions and 18 smoke executions** were recorded across eight complete batches. The expanded cohort uses seeds 1077, 1078 and 1079; the variants share target scene groups and are not independent observations to add to the 120-trial main evaluation.

| Expanded grasp strategy | Successful / total | Rate | Successful-only mean XY error |
| --- | ---: | ---: | ---: |
| Single fixed top | 18/27 | 66.7% | 0.478 cm |
| Single fixed side | 16/27 | 59.3% | 0.888 cm |
| Single automatic | **26/27** | **96.3%** | 0.621 cm |
| Multi fixed top | 17/27 | 63.0% | 0.357 cm |
| Multi automatic | **23/27** | **85.2%** | 0.570 cm |

![Expanded grasp success](evaluation/adaptive_manipulation_v3/analysis/grasp_success.png)

In 54 matched top-versus-automatic comparisons, automatic selection recovered 14 previously unsuccessful tasks (eight single-object and six multi-object), with no observed regression of a successful top case. This compares the V3 fixed-top control with the V3 automatic policy, not the historical original pipeline. Bottle fetching improved from 0/9 to 8/9 in single-object and 0/9 to 6/9 in multi-object conditions.

| Expanded adaptive condition | Result |
| --- | --- |
| Clear direct grasp | 9/9 complete |
| Blocked direct-only | 9/9 guard rejections; 0/9 complete |
| Blocked push-to-grasp | **9/9 complete**, no recorded distractor or robot-table contact |

![Expanded push clearance](evaluation/adaptive_manipulation_v3/analysis/push_clearance.png)

Mean estimated grasp clearance increased from 6.68 mm to 42.07 mm after pushing; mean final placement error was 0.350 cm. All nine pushes used +X and a 90-degree wrist orientation. Remaining automatic-grasp failures comprise three placement IK failures, one lift slip and one transport distractor-contact abort. The policy is geometry-based with AI perception; it is not a learned grasp policy or a general collision-free guarantee.

See [full V3 experimental report](evaluation/adaptive_manipulation_v3/README.md), [summary](evaluation/adaptive_manipulation_v3/analysis/summary.csv), [matched comparison](evaluation/adaptive_manipulation_v3/analysis/paired_summary.csv) and [runtime metadata](evaluation/adaptive_manipulation_v3/run_metadata.json). [Open V3 notebook in Colab](https://colab.research.google.com/github/jiahujiahu/Tabletop-Robot/blob/main/MIE1075_Adaptive_Manipulation_V3.ipynb). To regenerate recorded analysis without running physics:

```bash
python -m pip install pandas numpy matplotlib
python mie1075_v3_analysis.py evaluation/adaptive_manipulation_v3
python evaluation/adaptive_manipulation_v3/reproduce_extra.py
```

## Separate pre-grasp planning experiment

```bash
mkdir -p outputs
python mie1075_grasp_planning.py --object cup --out outputs/planning_cup.json
python mie1075_grasp_planning.py --object bottle --out outputs/planning_bottle.json
python mie1075_grasp_planning.py --object box --out outputs/planning_box.json
```

The planner checks IK reachability, joint limits and robot–table collisions, and searches for joint-space RRT approach waypoints. Collision checking is limited to the implemented checks. A successful route is not evidence of a successful grasp. These routes do not drive the reported 30 pick-and-place trials; side grasps are not executed by that workflow.

## Dataset generation and training (optional)

```bash
python mie1075_make_dataset.py --out mie1075_dataset --per-class 60 --seed 1075
```

The generator produces 180 labelled RGB images (60 per class), split into 126 training, 27 validation and 27 test images. PyBullet segmentation is used to generate labels. The detector operates on RGB images at inference time. The latest notebook trains from `yolo26n.pt` for 20 epochs at image size 320 and evaluates the held-out test set.

To retrain, work in a **separate copy** of the repository: `MIE1075v2.ipynb` writes to the same checkpoint location as the saved final model. Do not overwrite the original checkpoint accidentally. A GPU runtime is recommended for training.

## macOS troubleshooting and known issue

On the tested Apple M1 Mac, the original Intel Anaconda environment failed to build PyBullet with pip. A separate Python 3.11 environment subsequently passed imports with NumPy 1.26.4, OpenCV 4.11.0 (pip 4.11.0.86), PyBullet (pip metadata 3.2.5), PyTorch 2.2.2 and Ultralytics 8.4.224. The exported Conda file records PyBullet as 3.25; these are different package-manager version labels and are not asserted to be identical across platforms.

**Important:** this environment is not a working end-to-end configuration. Independent PyBullet DIRECT and GUI connections passed, but both full demos segfaulted during PyTorch `fuse_conv_bn_weights()` in YOLO inference initialization. Limiting thread counts did not resolve the crash. The root cause remains unconfirmed. The three headless demos subsequently succeeded in Colab. Prefer Colab or a separately tested native ARM64/Linux/Windows environment; do not modify the final algorithm merely to work around this local failure.

For PyBullet installation failure, a Conda-forge build may avoid source compilation. For a NumPy/OpenCV import error on the affected environment, the repair that passed imports was:

```bash
python -m pip uninstall -y numpy opencv-python opencv-python-headless opencv-contrib-python opencv-contrib-python-headless
conda install -c conda-forge numpy=1.26.4 --force-reinstall -y
python -m pip install --no-cache-dir --no-deps --only-binary=:all: opencv-python==4.11.0.86
```

This repair did not solve the subsequent PyTorch inference crash. To collect a useful stack trace:

```bash
python -X faulthandler -u mie1075_live_demo.py --object box --gif outputs/box_demo.gif
```

## Limitations and next steps

- Known rigid object geometry; the original evaluation uses one object per scene, and the adaptive follow-up tests only small static-distractor scenes. No physical robot or real camera noise validation.
- The box uses top-face depth points when suitable; placement uses simulator object position to calculate the held-object height offset.
- The original batch workflow uses top grasp and joint interpolation. The extension has demonstrated RRT approach/carry execution and straight-line box pushing in three simple cases each, not fully collision-free manipulation.
- The extended evaluation adds 90 trials and a small paired ablation; lifting stability remains the main observed failure mode in the original pipeline. The legacy side grasp failed at IK approach in all 90 full-set cases. V1 reached grasp in three matched cases and completed one; V2 completed all three with bilateral finger contact. The exploratory lift predictor underperformed the majority baseline.
- V3 demonstrates automatic top/side selection and completed restricted push-to-grasp in the expanded simulation. Bottle top-grasp planning remains infeasible in the tested V3 control; side fallback improves completion but placement IK, lift stability and distractor contact still cause failures. Generalized clutter, unknown-object evaluation, unrestricted 6D pose estimation and hardware validation remain unverified.

## Collaboration

Preserve the original checkpoint and recorded evaluation. Use a separate branch for extensions, save generated outputs separately and review changes before merging. Do not commit local paths, credentials or private course information. V3 is a separate experimental algorithm. This results update adds recorded data, analysis and documentation; the algorithm files, checkpoint and prior recorded results remain unchanged.
