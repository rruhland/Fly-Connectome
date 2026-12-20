# CL675 · Empty frames failed the detector check

[Protocol](PROTOCOL.md) · [Camera configuration](../../scripts/continual/opposite_view.py) · [Screen](screen.json) · [Separate negative memory intervention](../cl676_background_memory/README.md)

The external camera moved from the left to the right. Both registered camera configurations changed, including the gripper mount. For each roll, all 15 held placements gave two detections. The wrist clearance was at least 54.77 pixels. Both blanks also produced a detection. The held test alone is insufficient. Stop before motion.

The static inspection initially recursed when replacing the schedule in its own caller. The corrected code prepares both schedules before the replacement. Reproduce with the same private local simulation profile and `python -m scripts.continual.opposite_view -1`. Recorded CPU 4.63 s.
