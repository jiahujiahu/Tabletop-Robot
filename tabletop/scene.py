"""Scene geometry and joint measurements shared by planning and execution."""

import math

import numpy as np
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


def create_target(name, x, y, yaw, mass=0, *, variant=False):
    """Create a known rigid object; body ID is used only for labels and evaluation."""
    shape, radius, height, color = SPECS[name]
    # Deliberately keep the nominal size in the vision and grasp models.
    if variant and shape == "cylinder":
        radius *= 1.10 if name == "bottle" else 0.90
    if shape == "cylinder":
        collision = p.createCollisionShape(
            p.GEOM_CYLINDER, radius=radius, height=height
        )
        visual = p.createVisualShape(
            p.GEOM_CYLINDER, radius=radius, length=height, rgbaColor=color
        )
    else:
        half = (radius, radius * (0.72 if variant else 1), height / 2)
        collision = p.createCollisionShape(p.GEOM_BOX, halfExtents=half)
        visual = p.createVisualShape(p.GEOM_BOX, halfExtents=half, rgbaColor=color)
    return p.createMultiBody(
        baseMass=mass,
        baseCollisionShapeIndex=collision,
        baseVisualShapeIndex=visual,
        basePosition=(x, y, TABLE_Z + height / 2 + 0.004),
        baseOrientation=p.getQuaternionFromEuler((0, 0, yaw)),
    )


HOME_Q = (0, -0.5, 0, -2.0, 0, 1.5, 0.8)

DEST_XY = np.array((0.70, 0.10))
SUCCESS_TOLERANCE = 0.04  # metres; same as the notebook


def finger_contacts(robot, body):
    return {c[3] for c in p.getContactPoints(bodyA=robot, bodyB=body)} & {9, 10}


def build(name, x, y, yaw, *, variant=False):
    client = p.connect(p.DIRECT)
    if client < 0:
        raise RuntimeError("PyBullet could not start")
    p.setGravity(0, 0, -9.81)
    p.setAdditionalSearchPath(pybullet_data.getDataPath())
    p.loadURDF("plane.urdf")
    table_col = p.createCollisionShape(
        p.GEOM_BOX, halfExtents=(0.52, 0.47, TABLE_Z / 2)
    )
    table_vis = p.createVisualShape(
        p.GEOM_BOX, halfExtents=(0.52, 0.47, TABLE_Z / 2), rgbaColor=(0.7, 0.7, 0.7, 1)
    )
    table = p.createMultiBody(
        0, table_col, table_vis, basePosition=(0.48, 0.05, TABLE_Z / 2)
    )
    robot = p.loadURDF("franka_panda/panda.urdf", (0, 0, TABLE_Z), useFixedBase=True)
    for joint, angle in enumerate(HOME_Q):
        p.resetJointState(robot, joint, angle)
    for joint in (9, 10):
        p.resetJointState(robot, joint, 0.04)
    body = create_target(name, x, y, yaw, variant=variant)
    return table, robot, body


def add_distractors(name, x, y, count, seed):
    """Non-overlapping static distractors; same placements across paired modes."""
    rng = np.random.default_rng(seed)
    candidates = [
        (a, b) for a in (0.42, 0.53, 0.64) for b in (-0.25, -0.12, 0.02, 0.19)
    ]
    rng.shuffle(candidates)
    occupied = [(x, y), tuple(DEST_XY)]
    ids = []
    others = [k for k in CLASSES if k != name]
    for a, b in candidates:
        if any(math.hypot(a - u, b - v) < 0.125 for u, v in occupied):
            continue
        ids.append(
            create_target(
                others[len(ids) % len(others)],
                a,
                b,
                float(rng.uniform(-math.pi, math.pi)),
            )
        )
        occupied.append((a, b))
        if len(ids) == count:
            break
    if len(ids) != count:
        raise RuntimeError("Could not place requested distractors")
    return ids


def joint_positions(robot):
    return np.array([p.getJointState(robot, j)[0] for j in range(7)])


def tcp(robot):
    state = p.getLinkState(robot, 11, computeForwardKinematics=True)
    return state[4], state[5]


def radius(name):
    return SPECS[name][1] * (math.sqrt(2) if name == "box" else 1.0)
