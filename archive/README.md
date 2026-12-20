# Earlier experiments

These files preserve the data loaders, notebooks and experiments used before the controller was split into modules. Start with the [current notebook](../Tabletop_Robot.ipynb) for the final system.

[Original project notes](LEGACY.md) describe the older repository layout. The trained detector now lives at `../models/best.pt`. Run older scripts from this directory and pass that path to their weights option where supported. Historical notebooks may assume the old directory structure. For an exact copy of those paths, use [the earlier checkout](https://github.com/jiahujiahu/Tabletop-Robot/tree/7e8383212acd23f1f232194696a11ce130e52f53).

The active controller does not import any module here. Verification checks the five original simulation files against the hashes recorded during training.
