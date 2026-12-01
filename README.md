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

The RRT experiment is independent of the evaluated pick-and-place pipeline. No learned grasp-quality or motion-planning model was trained.

## Repository guide

| File | Purpose |
| --- | --- |
| `MIE1075_Quickstart.ipynb` | New entry point: run the existing trained model, demos, batch and planning experiments in Colab |
| `MIE1075v2.ipynb` | Final training and manipulation notebook |
| `MIE1075.ipynb` | Earlier notebook, retained for project history |
| `mie1075_make_dataset.py` | Synthetic dataset, camera rendering and world-coordinate unprojection |
| `mie1075_batch_trials.py` | End-to-end pick-and-place and batch evaluation |
| `mie1075_live_demo.py` | Interactive desktop GUI and headless GIF rendering |
| `mie1075_grasp_planning.py` | Separate top/side pre-grasp reachability and RRT experiment |
| `mie1075_final_results.csv` | Original 30-trial results; do not overwrite |
| `mie1075_results/detect/weights/best.pt` | Trained detector checkpoint |
| `requirements.txt` | General Python dependencies |
| `environment.yml` | Historical macOS environment export; imports passed, inference failed |
| `docs/Project Proposal.pdf` | Original project proposal |

The four Python scripts must remain together in the repository root. Run the commands below from that directory. Generated outputs are placed in `outputs/` to keep the source tree clean.

## Quick start (Google Colab)

[Open the Quickstart notebook in Colab](https://colab.research.google.com/github/jiahujiahu/Tabletop-Robot/blob/main/MIE1075_Quickstart.ipynb) after it has been committed to `main`. The notebook clones the repository, installs dependencies, verifies the checkpoint, checks model inference, generates GIFs and optionally repeats the experiments. A CPU runtime is sufficient in principle for inference; GPU is optional. This new notebook is a proposed reproduction workflow and has not been executed end-to-end during this documentation update.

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

**Important:** this environment is not a working end-to-end configuration. Independent PyBullet DIRECT and GUI connections passed, but both full demos segfaulted during PyTorch `fuse_conv_bn_weights()` in YOLO inference initialization. Limiting thread counts did not resolve the crash. The root cause remains unconfirmed. Prefer Colab or a separately tested native ARM64/Linux/Windows environment; do not modify the final algorithm merely to work around this local failure.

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

- Known rigid object geometry and one object per simulated scene; no physical robot, clutter or real camera noise validation.
- The box uses top-face depth points when suitable; placement uses simulator object position to calculate the held-object height offset.
- The evaluated workflow uses a top grasp and joint interpolation, not integrated full collision-aware RRT motion execution. Pushing is not implemented.
- Further independent seeds, ablation studies and error analysis would strengthen the evaluation; these are proposed work, not existing results.

## Collaboration

Preserve the original checkpoint and recorded evaluation. Use a separate branch for extensions, save generated outputs separately and review changes before merging. Do not commit local paths, credentials or private course information. The cleanup introduces documentation and a reproduction notebook only; existing algorithm code and recorded results are unchanged.
