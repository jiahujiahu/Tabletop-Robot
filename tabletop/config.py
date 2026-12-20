"""Deterministic experiment design. Distances in metres, angles in radians."""

import math
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
MODELS = ROOT / "models"
OBJECTS = ("cup", "bottle", "box")
LAYOUTS = ("single", "multi", "clear", "blocked", "control")
POLICIES = ("geometry", "ml", "rl")
GUARD = 0.018
MIN_VISUAL_PUSH = 0.035
MIN_IOU = 0.50
FINGERS = (9, 10)
CLEARANCE = 0.001
LIFT = 0.075
RELEASE = 0.012


@dataclass(frozen=True)
class Settings:
    pool: int = 3
    side_budget: int = 42
    rrt_iterations: int = 90
    detours: int = 2
    step_rad: float = 0.035
    retries: int = 1
    max_slip: float = 0.014
    force_floor: float = 0.25
    min_balance: float = 0.12
    max_obs_retries: int = 1
    min_opposition: float = 0.35
    max_penetration: float = 0.008
    image_log: bool = False
    record_gif: bool = False
    hand_clearance_m: float = 0.0
    screening: str = "buffered"
    planner: str = "shortcut"
    rank_grasps: bool = True
    bottle_test: bool = True
    allow_push: bool = True
    rgb_sigma: float = 0.0
    depth_sigma_mm: float = 0.0
    shape_variant: bool = False
    compensate_tilt: bool = False

    def test_lift(self, name):
        return self.bottle_test and name == "bottle"

    def __post_init__(self):
        for key, expected in self.__annotations__.items():
            value = getattr(self, key)
            if expected is float:
                ok = type(value) in (int, float) and math.isfinite(value)
            else:
                ok = type(value) is expected
            if not ok:
                raise ValueError(
                    f"Invalid value for {key}"
                    if key != "hand_clearance_m"
                    else "Invalid --hand-clearance-mm"
                )
        if self.planner not in ("direct", "rrt", "star", "shortcut"):
            raise ValueError("Unknown planner")
        if not (0 <= self.rgb_sigma <= 80 and 0 <= self.depth_sigma_mm <= 30):
            raise ValueError("Noise exceeds the supported range")
        if not 0 <= self.hand_clearance_m <= 0.02:
            raise ValueError("--hand-clearance-mm must be between 0 and 20")
        if self.screening not in ("initial", "buffered"):
            raise ValueError("Unknown kinematic screening profile")
        if not (1 <= self.pool <= 12 and 1 <= self.side_budget <= 180):
            raise ValueError("--pool must be 1–12 and --side-budget must be 1–180")
        if self.rrt_iterations < 0 or self.detours < 0 or not 0 <= self.retries <= 2:
            raise ValueError(
                "Search budgets cannot be negative. Set --retries to 0, 1 or 2."
            )
        if not (
            0 < self.step_rad <= 0.06
            and 0 < self.max_slip < 0.10
            and self.force_floor > 0
            and 0 <= self.min_balance <= 1
            and 0 <= self.min_opposition <= 1
            and 0 < self.max_penetration <= 0.02
            and 0 <= self.max_obs_retries <= 2
        ):
            raise ValueError("Invalid sampling or contact thresholds")


@dataclass(frozen=True)
class Case:
    seed: int
    trial: int
    name: str
    layout: str
    x: float
    y: float
    yaw: float
    camera: int
    mass: float = 0.10
    friction: float = 0.5
    offset: float = 0.0
    randomized: bool = False

    @property
    def adaptive(self):
        return self.layout in ("blocked", "control", "clear")

    @property
    def uid(self):
        return f"{self.seed}_{self.trial}_{self.name}_{self.layout}"

    def row(self):
        return asdict(self)


def cases(seeds, trials, objects=OBJECTS, layouts=LAYOUTS, randomized=False):
    """Use V3's 10-draw sequence for the first ten scenes, independent of filters."""
    if not 1 <= trials <= 1000:
        raise ValueError("--trials must be between 1 and 1000")
    for items, allowed in ((objects, OBJECTS), (layouts, LAYOUTS), (seeds, None)):
        if (
            not items
            or len(set(items)) != len(items)
            or (allowed and not set(items) <= set(allowed))
        ):
            raise ValueError("Invalid, duplicate or empty selection")
    if any(s < 0 for s in seeds):
        raise ValueError("Seeds must be 0 or greater")
    if "box" not in objects and set(layouts).isdisjoint({"single", "multi"}):
        raise ValueError("Adaptive scenes require a box")
    for seed in seeds:
        rng = np.random.default_rng(seed)
        for block in range((trials + 9) // 10):
            for name in OBJECTS:
                for j in range(1, 11):
                    trial = 10 * block + j
                    x, y, yaw = (
                        rng.uniform(0.44, 0.62),
                        rng.uniform(-0.12, 0.08),
                        rng.uniform(-math.pi, math.pi),
                    )
                    cam = int(rng.integers(0, 2**31 - 1))
                    if trial > trials or name not in objects:
                        continue
                    domain = np.random.default_rng([cam, seed, trial, 441])
                    mass, friction = (
                        (domain.uniform(0.075, 0.14), domain.uniform(0.35, 0.85))
                        if randomized
                        else (0.1, 0.5)
                    )
                    standoff = domain.uniform(0.076, 0.085) if randomized else 0.078
                    far = domain.uniform(0.15, 0.205) if randomized else 0.18
                    for layout in layouts:
                        adaptive = layout not in ("single", "multi")
                        if adaptive and name != "box":
                            continue
                        yield Case(
                            seed,
                            trial,
                            name,
                            layout,
                            min(x, 0.55) if adaptive else x,
                            min(y, 0.02) if adaptive else y,
                            0.0 if adaptive else yaw,
                            cam,
                            mass,
                            friction,
                            (far if layout == "clear" else standoff)
                            if adaptive
                            else 0.0,
                            randomized,
                        )


class Abort(RuntimeError):
    """An expected episode failure. Programming errors should propagate."""


class Recoverable(Abort):
    """A failed closure or short test lift that may permit a guarded retry."""
