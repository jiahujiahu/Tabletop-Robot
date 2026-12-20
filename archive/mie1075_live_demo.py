"""Interactive presentation of the verified MIE1075 pick-and-place workflow.

Files needed in same folder: mie1075_batch_trials.py, mie1075_make_dataset.py,
and trained best.pt. Mac: python mie1075_live_demo.py --gui --weights best.pt
Colab: !python /content/mie1075_live_demo.py --object box --weights /content/best.pt

The GUI runs the simulated steps as they happen. In headless Colab, an
animation GIF is saved after the run; GIF playback is not live operation.
"""

import argparse
from pathlib import Path
from unittest.mock import patch
import time

import numpy as np
from PIL import Image, ImageDraw
import pybullet as p
from ultralytics import YOLO

import mie1075_batch_trials as batch
from mie1075_make_dataset import CLASSES, TABLE_Z


def camera_frame(label, width=480, height=360):
    view = p.computeViewMatrix([0.78, -0.84, 1.55],
                               [0.52, 0.02, TABLE_Z], [0, 0, 1])
    proj = p.computeProjectionMatrixFOV(55, width / height, 0.1, 3.0)
    _, _, rgba, _, _ = p.getCameraImage(
        width, height, viewMatrix=view, projectionMatrix=proj,
        renderer=p.ER_TINY_RENDERER)
    frame = Image.fromarray(np.asarray(rgba, dtype=np.uint8)
                            .reshape(height, width, 4)[:, :, :3].copy())
    ImageDraw.Draw(frame).text((12, 12), label, fill="black", stroke_width=2,
                               stroke_fill="white")
    return frame


def choose_scene(seed, name, trial_index):
    """Use the same random scene as the specified row of the batch test."""
    rng = np.random.default_rng(seed)
    for kind in CLASSES:
        for i in range(1, trial_index + 1 if kind == name else 11):
            x = float(rng.uniform(0.44, 0.62))
            y = float(rng.uniform(-0.12, 0.08))
            yaw = float(rng.uniform(-np.pi, np.pi))
            camera_seed = int(rng.integers(0, 2**31 - 1))
            if kind == name and i == trial_index:
                return x, y, yaw, camera_seed
    raise ValueError("Scene was not found")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--object", choices=CLASSES,
                    help="omit this to select an object interactively")
    ap.add_argument("--trial", type=int, default=1, help="batch scene 1 to 10")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--weights", type=Path, help="path to trained best.pt")
    ap.add_argument("--gui", action="store_true", help="local desktop PyBullet GUI")
    ap.add_argument("--speed", type=float, default=4,
                    help="GUI playback: 1 = simulation speed, 4 = four times faster")
    ap.add_argument("--gif", type=Path, default=Path("mie1075_demo.gif"),
                    help="animation output in headless mode")
    args = ap.parse_args()
    if not 1 <= args.trial <= 10 or args.speed <= 0:
        ap.error("--trial must be 1..10 and --speed positive")
    name = args.object or input("Select object (cup/bottle/box): ").strip().lower()
    if name not in CLASSES:
        ap.error(f"Object must be one of: {', '.join(CLASSES)}")
    weights = batch.find_weights(args.weights)
    model = YOLO(str(weights))
    x, y, yaw, camera_seed = choose_scene(args.seed, name, args.trial)
    frames = []
    physics_steps = 0
    real_steps = batch.steps
    real_connect = p.connect
    real_disconnect = p.disconnect

    def connect(mode, *a, **kw):
        if args.gui and mode == p.DIRECT:
            return real_connect(p.GUI, *a, **kw)
        return real_connect(mode, *a, **kw)

    def disconnect(*a, **kw):
        if args.gui and p.isConnected():
            input("Demo finished. Press Enter to close PyBullet GUI...")
        return real_disconnect(*a, **kw)

    def animate_steps(n):
        nonlocal physics_steps
        for offset in range(0, n, 120):
            chunk = min(120, n - offset)
            if args.gui:
                for _ in range(chunk):
                    p.stepSimulation()
                    time.sleep(1.0 / (240.0 * args.speed))
            else:
                real_steps(chunk)
            physics_steps += chunk
            if not args.gui and args.gif:
                frames.append(camera_frame(f"{name}  |  {physics_steps/240:.1f} s"))

    # Only this demo call changes connection mode and animation. Batch testing
    # code remains untouched and retains its known success criteria.
    with patch.object(p, "connect", connect), patch.object(p, "disconnect", disconnect), \
         patch.object(batch, "steps", animate_steps):
        result = batch.trial(model, name, x, y, yaw, camera_seed)
    if frames and args.gif:
        args.gif.parent.mkdir(parents=True, exist_ok=True)
        frames[0].save(args.gif, save_all=True, append_images=frames[1:],
                       duration=90, loop=0, optimize=True)
        print("Animation saved:", args.gif)
    print("Object:", name, "trial:", args.trial)
    print("Success:", result["success"], "stage:", result["stage"])
    print("Final XY error (m):", result["final_xy_error_m"])
    if result["error"]:
        print("Reason:", result["error"])


if __name__ == "__main__":
    main()
