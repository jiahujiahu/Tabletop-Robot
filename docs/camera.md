# Checking an RGB-D recording

Use this offline check to inspect a calibrated camera before considering a hardware experiment. It runs the supplied detector and reports the median visible surface point in table coordinates. A surface point is insufficient to command a grasp. The command does not connect to an arm.

Save one undistorted frame as a NumPy archive. The depth and RGB pixels must be aligned, with the same height and width.

| Key | Expected input |
| --- | --- |
| `rgb` | H × W × 3 unsigned 8-bit RGB image |
| `depth_m` | H × W floating-point depth along the camera Z axis in metres. Zero or NaN marks missing depth |
| `K` | 3 × 3 intrinsics in pixels for the aligned image |
| `camera_to_table` | 4 × 4 rigid transformation from camera to table, translation in metres |

```python
import numpy as np

np.savez("frame.npz", rgb=rgb, depth_m=depth_m, K=K, camera_to_table=camera_to_table)
```

Run `python -m studies.camera frame.npz` from the project root. The function back-projects valid pixels in the central half of each detection and takes their median after transforming them to table coordinates. It rejects invalid calibration and boxes with fewer than nine valid samples.

Compare estimates with measured reference points at several positions and heights. Check units, image alignment and the direction of the transform before interpreting a discrepancy. The training images are synthetic. No physical camera or physical robot was available for validation.
