"""Generate 180 labelled synthetic RGB images for the MIE 1075 proposal.

Colab: !python mie1075_make_dataset.py --out /content/mie1075_dataset
The generated labels use YOLO's normalized class x_center y_center width height.
Object IDs from PyBullet's segmentation image are used ONLY to create labels,
not as input to the object detector during training or evaluation.
"""
import argparse
from pathlib import Path
import random

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p
import pybullet_data

W, H = 640, 480
TABLE_Z = 0.63
CLASSES = ("cup", "bottle", "box")
SPECS = {
    "cup": ("cylinder", 0.032, 0.080, (0.15, 0.48, 0.90, 1)),
    "bottle": ("cylinder", 0.022, 0.135, (0.22, 0.72, 0.50, 1)),
    "box": ("box", 0.035, 0.070, (0.85, 0.44, 0.28, 1)),
}


def create_target(name, x, y, yaw):
    shape, radius, height, color = SPECS[name]
    if shape == "cylinder":
        collision = p.createCollisionShape(p.GEOM_CYLINDER, radius=radius, height=height)
        visual = p.createVisualShape(p.GEOM_CYLINDER, radius=radius, length=height,
                                     rgbaColor=color)
    else:
        half = (radius, radius, height / 2)
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(baseMass=0, baseCollisionShapeIndex=collision,
                             baseVisualShapeIndex=visual,
                             basePosition=(x, y, TABLE_Z + height / 2 + 0.004),
                             baseOrientation=p.getQuaternionFromEuler((0, 0, yaw)))


def render(rng):
    eye = [0.55 + rng.uniform(-0.07, 0.07),
           -0.50 + rng.uniform(-0.08, 0.08),
           1.55 + rng.uniform(-0.08, 0.08)]
    view = p.computeViewMatrix(eye, [0.52, 0.00, TABLE_Z], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(60, W / H, 0.1, 3.0)
    _, _, rgba, _, segmentation = p.getCameraImage(
        W, H, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER)
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3]
    mask = np.asarray(segmentation, dtype=np.int32).reshape(H, W)
    return rgb, mask


def box_from_mask(mask, body_id):
    ys, xs = np.where(mask == body_id)
    if len(xs) < 25:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=Path("mie1075_dataset"))
    ap.add_argument("--per-class", type=int, default=60)
    ap.add_argument("--seed", type=int, default=1075)
    args = ap.parse_args()
    if args.per_class < 20:
        ap.error("Use at least 20 images per class so each split has examples.")
    root = args.out.resolve()
    rng = random.Random(args.seed)
    for split in ("train", "val", "test"):
        for kind in ("images", "labels"):
            (root / kind / split).mkdir(parents=True, exist_ok=True)
    (root / "data.yaml").write_text(
        f"path: {root}\ntrain: images/train\nval: images/val\n"
        "test: images/test\nnames:\n  0: cup\n  1: bottle\n  2: box\n",
        encoding="utf-8")
    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("Could not start PyBullet")
    try:
        p.setAdditionalSearchPath(pybullet_data.getDataPath())
        p.loadURDF("plane.urdf")
        table_col = p.createCollisionShape(p.GEOM_BOX, halfExtents=(0.52, 0.47, TABLE_Z / 2))
        table_vis = p.createVisualShape(p.GEOM_BOX,
                                        halfExtents=(0.52, 0.47, TABLE_Z / 2),
                                        rgbaColor=(0.7, 0.7, 0.7, 1))
        table = p.createMultiBody(0, table_col, table_vis, basePosition=(0.48, 0.05, TABLE_Z / 2))
        robot = p.loadURDF("franka_panda/panda.urdf", (0, 0, TABLE_Z), useFixedBase=True)
        for joint, q in enumerate((0, -0.5, 0, -2.0, 0, 1.5, 0.8)):
            p.resetJointState(robot, joint, q)
        for joint in (9, 10):
            p.resetJointState(robot, joint, 0.04)
        for cls, name in enumerate(CLASSES):
            for i in range(args.per_class):
                # Split by generated scene, not by near-duplicate video frame.
                ratio = i / args.per_class
                split = "train" if ratio < 0.70 else ("val" if ratio < 0.85 else "test")
                p.changeVisualShape(table, -1, rgbaColor=(*rng.choice(
                    ((0.72, 0.72, 0.69), (0.55, 0.58, 0.62), (0.76, 0.69, 0.57))), 1))
                body = create_target(name, rng.uniform(0.40, 0.72),
                                     rng.uniform(-0.23, 0.13),
                                     rng.uniform(-3.14, 3.14))
                rgb, mask = render(rng)
                bbox = box_from_mask(mask, body)
                if bbox is None:
                    p.removeBody(body)
                    raise RuntimeError(f"Object {name} invisible in scene {i}; adjust camera/placement")
                x1, y1, x2, y2 = bbox
                xc, yc = (x1 + x2) / (2 * W), (y1 + y2) / (2 * H)
                bw, bh = (x2 - x1) / W, (y2 - y1) / H
                stem = f"{name}_{i:03d}"
                Image.fromarray(rgb).save(root / "images" / split / (stem + ".png"))
                (root / "labels" / split / (stem + ".txt")).write_text(
                    f"{cls} {xc:.6f} {yc:.6f} {bw:.6f} {bh:.6f}\n", encoding="utf-8")
                if i == 0:
                    preview = Image.fromarray(rgb)
                    ImageDraw.Draw(preview).rectangle(bbox, outline="red", width=3)
                    preview.save(root / f"preview_{name}.png")
                p.removeBody(body)
            print(f"{name}: {args.per_class} images")
        print(f"Dataset saved to {root}")
    finally:
        p.disconnect()


if __name__ == "__main__":
    main()
