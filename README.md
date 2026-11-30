# MIE1075 — Household Object Fetching Robot

A PyBullet simulation of a Franka Panda robotic arm that identifies household objects and aims to relocate selected items to designated tabletop areas.

## Current implementation

- Tabletop scene, robot and virtual RGB camera
- Synthetic RGB dataset with 180 images across cup, bottle and box classes
- Automatic YOLO bounding-box labels using PyBullet segmentation (label generation only)
- 70/15/15 train/validation/test split
- YOLO training, test evaluation and prediction notebook

## Repository layout

```text
MIE1075-Tabletop-Robot/
├── mie1075_make_dataset.py
├── MIE1075.ipynb
├── requirements.txt
├── .gitignore
├── README.md
└── docs/
    └── Project Proposal.pdf
```

## Getting started

Clone this repository and install the dependencies in a Python environment:

```bash
python -m pip install -r requirements.txt
python mie1075_make_dataset.py --out mie1075_dataset
```

The dataset generator creates `data.yaml`, images and YOLO labels. Its default seed is 1075.

### Training in Google Colab

Open `MIE1075.ipynb` in Colab. Upload `mie1075_make_dataset.py` to `/content` (or clone the repository and change to its directory), then run the notebook cells in order. A GPU runtime is recommended. The notebook trains YOLO using `yolo26n.pt` and stores results under `/content/mie1075_results/detect`. The Google Drive backup cell is optional; it requires Drive access. Trained model weights and generated datasets are not included in this repository.

## Remaining work

- [ ] Known-position arm motion test
- [ ] RGB-D localization using detected bounding boxes and camera calibration
- [ ] Top and side grasp candidates
- [ ] Reachability and collision checking
- [ ] Collision-aware motion planning
- [ ] Physical pick, transfer and place
- [ ] Non-prehensile pushing and re-detection
- [ ] Interactive end-to-end demo
- [ ] Manipulation and end-to-end evaluation

## Collaboration

Use a separate feature branch for each module and open a pull request into `main`. Keep generated datasets, weights and experiment runs outside Git. Do not commit credentials or API tokens.

This is a course project in progress. The remaining-work checklist describes planned capabilities, not completed or validated functions.
