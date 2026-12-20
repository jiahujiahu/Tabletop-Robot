# Recorded runs

These accelerated replays sample the executed motor trajectory. The camera skips temporary planning states. Use the commands from the repository root to record a fresh run.

## Bottle pickup

The short lift checks the grip before the arm carries the bottle.

![Side grasp, lift and release](bottle.gif)

```bash
python -m tabletop demo --object bottle --layout multi --policy ml --seed 1076 --gif
```

## Push before grasping

Watch the box move away from the bottle. A second observation confirms the displacement.

![Box pushed into open space](push.gif)

```bash
python -m tabletop demo --object box --layout blocked --policy ml --seed 1076 --gif
```

## Carry detour

The orange sphere blocks the lifted cup. The planner checks the cup and the arm along a joint-space detour.

![Cup carried around a fixed sphere](detour.gif)

```bash
python -m tabletop.detour --radius-mm 14 --planner shortcut --gif
```

## Recovery in the same scene

The measured grip invalidates a predicted carry path. The robot releases the bottle, withdraws, observes again and selects a second pose. Keep randomization on to recover this scene.

![Bottle released and regrasped](recovery.gif)

```bash
python -m tabletop demo --object bottle --layout multi --policy ml --randomize --seed 5106 --gif
```
