"""Optional replay camera. Render executed states only, never planner snapshots."""

import math

import numpy as np
import pybullet as p
from PIL import Image, ImageDraw, ImageFont

WIDTH, HEIGHT = 480, 300


class Replay:
    def __init__(self, folder, case, goal, table_z):
        self.path = folder / "replay.gif"
        self.title = (
            f"{case.name.capitalize()}   /   {case.layout}   /   seed {case.seed}"
        )
        self.frames = []
        self.durations = []
        self.stage = None
        self.ticks = 0
        self.view = p.computeViewMatrix(
            [1.1, -0.88, 1.34], [0.455, 0.01, 0.79], [0, 0, 1]
        )
        self.projection = p.computeProjectionMatrixFOV(37, WIDTH / HEIGHT, 0.05, 3)
        # Project the placement tolerance onto the tabletop. This overlay never
        # enters the detector image or the collision world.
        vp = np.reshape(self.projection, (4, 4), order="F") @ np.reshape(
            self.view, (4, 4), order="F"
        )
        x, y, r = goal
        self.ring = []
        for theta in np.linspace(0, math.tau, 49):
            a, b, _, w = vp @ [
                x + r * math.cos(theta),
                y + r * math.sin(theta),
                table_z,
                1,
            ]
            self.ring.append(((1 + a / w) * WIDTH / 2, (1 - b / w) * HEIGHT / 2))
        self.font = ImageFont.load_default(size=15)

    def tick(self, stage):
        self.ticks += 1
        if stage != self.stage or self.ticks % 130 == 0:
            self.capture(stage, 160 if stage != self.stage else 80)

    def capture(self, stage, duration):
        _, _, rgba, _, _ = p.getCameraImage(
            WIDTH,
            HEIGHT,
            viewMatrix=self.view,
            projectionMatrix=self.projection,
            renderer=p.ER_TINY_RENDERER,
            flags=p.ER_NO_SEGMENTATION_MASK,
        )
        canvas = Image.new("RGB", (WIDTH, HEIGHT + 40), "#122433")
        canvas.paste(
            Image.fromarray(
                np.asarray(rgba, dtype=np.uint8).reshape(HEIGHT, WIDTH, 4)[:, :, :3]
            )
        )
        draw = ImageDraw.Draw(canvas)
        if stage not in {"place", "release", "retreat", "complete"}:
            for i in range(0, 48, 3):
                draw.line(self.ring[i : i + 3], fill="#ffeb89", width=2)
        draw.text(
            (16, HEIGHT + 20), self.title, fill="white", font=self.font, anchor="lm"
        )
        draw.text(
            (WIDTH - 16, HEIGHT + 20),
            stage.replace("_", " ").upper(),
            fill="#87e7cf",
            font=self.font,
            anchor="rm",
        )
        self.frames.append(canvas.quantize(colors=160))
        self.durations.append(duration)
        self.stage = stage

    def finish(self, stage):
        self.capture(stage, 1200)
        self.frames[0].save(
            self.path,
            save_all=True,
            append_images=self.frames[1:],
            loop=0,
            duration=self.durations,
            disposal=2,
            optimize=False,
        )
