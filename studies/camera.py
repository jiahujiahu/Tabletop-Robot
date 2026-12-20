"""Inspect an aligned RGB-D frame offline. This module never commands a robot."""

import argparse
import json
from pathlib import Path

import numpy as np

from tabletop.config import MODELS


def project(depth_m, bounds, intrinsics, camera_to_table):
    """Median visible surface in the inner half of a detection, in table metres."""
    depth = np.asarray(depth_m, dtype=float)
    k = np.asarray(intrinsics, dtype=float)
    transform = np.asarray(camera_to_table, dtype=float)
    if depth.ndim != 2 or k.shape != (3, 3) or transform.shape != (4, 4):
        raise ValueError("Expected depth H×W, a 3×3 camera matrix and 4×4 transform")
    rotation = transform[:3, :3]
    if (
        not np.isfinite(k).all()
        or not np.isfinite(transform).all()
        or min(k[0, 0], k[1, 1]) <= 0
        or not np.allclose(k[2], [0, 0, 1])
        or not np.isclose(np.linalg.det(rotation), 1, atol=1e-4)
        or not np.allclose(rotation.T @ rotation, np.eye(3), atol=1e-4)
        or not np.allclose(transform[3], [0, 0, 0, 1])
    ):
        raise ValueError("Invalid camera calibration")
    x1, y1, x2, y2 = bounds
    if not (0 <= x1 < x2 <= depth.shape[1] and 0 <= y1 < y2 <= depth.shape[0]):
        raise ValueError("Detection outside frame")
    dx, dy = (x2 - x1) / 4, (y2 - y1) / 4
    v, u = np.mgrid[int(y1 + dy) : int(y2 - dy), int(x1 + dx) : int(x2 - dx)]
    z = depth[v, u]
    valid = np.isfinite(z) & (z > 0)
    if valid.sum() < 9:
        raise ValueError("Insufficient depth inside detection")
    pixels = np.stack((u[valid], v[valid], np.ones(valid.sum())))
    xyz = np.linalg.solve(k, pixels) * z[valid]
    return np.median(rotation @ xyz, axis=1) + transform[:3, 3]


def main():
    from ultralytics import YOLO

    from tabletop.vision import detect

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "frame", type=Path, help="NPZ with rgb, depth_m, K and camera_to_table"
    )
    args = parser.parse_args()
    with np.load(args.frame, allow_pickle=False) as frame:
        rgb, depth, k, transform = (
            frame[name] for name in ("rgb", "depth_m", "K", "camera_to_table")
        )
    if (
        rgb.dtype != np.uint8
        or rgb.shape != (*depth.shape, 3)
        or depth.ndim != 2
        or depth.dtype.kind != "f"
    ):
        parser.error("Expected aligned uint8 RGB and float depth in metres")
    rows = []
    for label, confidence, bounds in detect(YOLO(str(MODELS / "best.pt")), rgb, 0.25):
        point = project(depth, bounds, k, transform)
        rows.append(
            dict(label=label, confidence=confidence, visible_surface_m=point.tolist())
        )
    print(json.dumps(rows, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
