MIE1075 additional code

Requires Python, pybullet, numpy, pillow, ultralytics and your trained best.pt.
Keep all four .py files in one directory. The two new scripts are mie1075_live_demo.py and mie1075_grasp_planning.py.

Mac desktop PyBullet GUI (choose object via prompt):
  python mie1075_live_demo.py --gui --weights best.pt --speed 1

Colab animation (upload/extract four .py files and best.pt into /content):
  !python /content/mie1075_live_demo.py --object box --weights /content/best.pt --gif /content/mie1075_demo.gif
  from IPython.display import Image, display
  display(Image(filename="/content/mie1075_demo.gif"))

Planning subsystem experiment:
  !python /content/mie1075_grasp_planning.py --object box --weights /content/best.pt --out /content/mie1075_planning.json

The animation reuses the verified single-trial pipeline; Colab GIF is rendered after simulation. --gui plays the simulation as it runs on a desktop. The planning experiment compares two pre-grasp approach configurations with a joint-space RRT, outputs candidates/waypoints, and does not execute side grasps or alter the verified 29/30 batch evaluation. Do not report the planner as a validated full pick-and-place planner without further integration/testing.
