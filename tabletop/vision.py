"""RGB-D localization. The segmentation mask is used only to score detections."""

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw

from .scene import CLASSES, SPECS, TABLE_Z, H, W, radius


def render(rng, return_camera=False):
    """Render RGB, depth buffer, segmentation, and optionally exact camera matrices."""
    eye = [
        0.55 + rng.uniform(-0.07, 0.07),
        -0.50 + rng.uniform(-0.08, 0.08),
        1.55 + rng.uniform(-0.08, 0.08),
    ]
    view = p.computeViewMatrix(eye, [0.52, 0, TABLE_Z], [0, 0, 1])
    projection = p.computeProjectionMatrixFOV(60, W / H, 0.1, 3.0)
    _, _, rgba, depth, segmentation = p.getCameraImage(
        W, H, viewMatrix=view, projectionMatrix=projection, renderer=p.ER_TINY_RENDERER
    )
    rgb = np.asarray(rgba, dtype=np.uint8).reshape(H, W, 4)[:, :, :3].copy()
    depth = np.asarray(depth, dtype=np.float32).reshape(H, W)
    mask = np.asarray(segmentation, dtype=np.int32).reshape(H, W)
    if return_camera:
        return rgb, mask, depth, view, projection
    return rgb, mask, depth


def unproject(x, y, depth_buffer, view, projection):
    """Map a pixel and PyBullet depth-buffer sample into a world-space point."""
    vp = np.asarray(projection).reshape(4, 4, order="F") @ np.asarray(view).reshape(
        4, 4, order="F"
    )
    ndc = np.array(
        [2 * (x + 0.5) / W - 1, 1 - 2 * (y + 0.5) / H, 2 * float(depth_buffer) - 1, 1.0]
    )
    world = np.linalg.solve(vp, ndc)
    return world[:3] / world[3]


def box_from_mask(mask, body_id):
    ys, xs = np.where(mask == body_id)
    if len(xs) < 25:
        return None
    return int(xs.min()), int(ys.min()), int(xs.max()) + 1, int(ys.max()) + 1


def detect(model, rgb, threshold):
    result = model.predict(
        Image.fromarray(rgb), imgsz=320, conf=threshold, device="cpu", verbose=False
    )[0]
    return [
        (model.names[int(b.cls.item())], float(b.conf.item()), b.xyxy[0].cpu().numpy())
        for b in result.boxes
    ]


def iou(a, b):
    if a is None or b is None:
        return 0.0
    left = max(a[0], b[0])
    right = min(a[2], b[2])
    top = max(a[1], b[1])
    bottom = min(a[3], b[3])
    inter = max(0, right - left) * max(0, bottom - top)
    union = (
        max(0, a[2] - a[0]) * max(0, a[3] - a[1])
        + max(0, b[2] - b[0]) * max(0, b[3] - b[1])
        - inter
    )
    return float(inter / union) if union > 0 else 0.0


def box_top_center(bounds, depth, view, projection):
    """Estimate the box center using only top-face RGB-D points in its detection."""
    x1, y1, x2, y2 = bounds
    top_z = TABLE_Z + SPECS["box"][2] + 0.004
    points = []
    for v in range(max(0, int(y1) + 2), min(H, int(y2) - 1), 3):
        for u in range(max(0, int(x1) + 2), min(W, int(x2) - 1), 3):
            if not 0 < depth[v, u] < 1:
                continue
            xyz = unproject(u, v, depth[v, u], view, projection)
            if abs(xyz[2] - top_z) < 0.007:
                points.append(xyz[:2])
    if len(points) < 15:
        return None
    points = np.asarray(points)
    span = np.ptp(points, axis=0)
    # Reject incomplete top faces and unrelated surfaces inside the box.
    if np.any(span < 0.045) or np.any(span > 0.12):
        return None
    low, high = np.percentile(points, [5, 95], axis=0)
    return (low + high) / 2


def xy_from_depth(name, bounds, depth, view, proj):
    """Use visible near-top surface points for known shapes; fallback to center depth."""
    if name == "box":
        xy = box_top_center(bounds, depth, view, proj)
        if xy is not None:
            return np.asarray(xy)
    # Center of visible horizontal top face can improve side-grasp positioning.
    x1, y1, x2, y2 = bounds
    z = TABLE_Z + SPECS[name][2] + 0.004
    pts = []
    for v in range(max(0, int(y1) + 1), min(H, int(y2)), 2):
        for u in range(max(0, int(x1) + 1), min(W, int(x2)), 2):
            if 0 < depth[v, u] < 1:
                pt = unproject(u, v, depth[v, u], view, proj)
                if abs(pt[2] - z) < 0.012:
                    pts.append(pt[:2])
    if len(pts) >= 10:
        pts = np.asarray(pts)
        span = np.ptp(pts, axis=0)
        r = radius(name)
        if np.all(span > 0.7 * r) and np.all(span < 2.6 * r):
            low, high = np.percentile(pts, [5, 95], axis=0)
            return (low + high) / 2
    u = int(np.clip((x1 + x2) / 2, 0, W - 1))
    v = int(np.clip((y1 + y2) / 2, 0, H - 1))
    if not 0 < depth[v, u] < 1:
        raise RuntimeError("Invalid center depth")
    return unproject(u, v, depth[v, u], view, proj)[:2]


def sensor_noise(rgb, depth, seed, rgb_sigma, depth_sigma_mm):
    """Perturb depth in metres, not in the camera's nonlinear depth buffer."""
    # Keep the two noise streams independent of the camera and pose draws.
    if rgb_sigma:
        rng = np.random.default_rng([seed, 772])
        rgb = np.clip(rgb + rng.normal(0, rgb_sigma, rgb.shape), 0, 255).astype(
            np.uint8
        )
    if depth_sigma_mm:
        rng = np.random.default_rng([seed, 773])
        near, far = 0.1, 3.0
        valid = (depth > 0) & (depth < 1)
        z = near * far / (far - (far - near) * depth[valid].astype(float))
        z = np.clip(z + rng.normal(0, depth_sigma_mm / 1000, z.shape), near, far)
        depth = depth.copy()
        depth[valid] = (far - near * far / z) / (far - near)
    return rgb, depth


def observe(
    model,
    name,
    body,
    cs,
    expected_other_names,
    image=None,
    *,
    rgb_sigma=0,
    depth_sigma_mm=0,
):
    rgb, mask, depth, view, proj = render(np.random.default_rng(cs), return_camera=True)
    rgb, depth = sensor_noise(rgb, depth, cs, rgb_sigma, depth_sigma_mm)
    ds = detect(model, rgb, 0.25)
    selected = {}
    for label, conf, bounds in ds:
        if label not in CLASSES:
            continue
        if label not in selected or conf > selected[label][0]:
            selected[label] = (conf, bounds)
    if image:
        im = Image.fromarray(rgb)
        draw = ImageDraw.Draw(im)
        for label, conf, bounds in ds:
            draw.rectangle(tuple(map(float, bounds)), outline="red", width=2)
            draw.text(
                (float(bounds[0]), float(bounds[1])), f"{label} {conf:.2f}", fill="red"
            )
        im.save(image)
    if name not in selected:
        raise RuntimeError("Requested class not detected")
    # These controlled scenes contain exactly one instance of each expected class.
    missing = set(expected_other_names) - set(selected)
    conf, bounds = selected[name]
    xy = xy_from_depth(name, bounds, depth, view, proj)
    others = [
        dict(name=o, xy=xy_from_depth(o, selected[o][1], depth, view, proj))
        for o in expected_other_names
        if o in selected
    ]
    # GT segmentation is used for scoring, not selection.
    target_iou = iou(bounds, box_from_mask(mask, body))
    return xy, others, conf, target_iou, len(ds), sorted(missing)
