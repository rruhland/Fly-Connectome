# CL1149 · Stable decisions under rotation still include false starts

[Protocol](PROTOCOL.md) · [Camera replay](../../scripts/continual/roll_challenge.py) · [Results](results.json)

Recreated the 120 light-wall cases in [CL1141](../cl1141_wall_challenge/README.md). Checked both image stream hashes before the transform and the unchanged wrist stream after it. Used the first decoded external paddle angle from [CL1147](../cl1147_blade_roll/README.md) after rendering distractors. This challenge covers blade alone. It does not evaluate the pose or learned bias variants.

The same 25 of 32 genuine decisions were timely and 26 were accepted. The same 18 of 80 negative cases activated. All were displaced substitutions, with 8, 7, 3 and 0 errors at 10, 30, 50 and 70 mm. No grants on 32 visible holds, eight hidden supports and eight near distractors. All eight additional exact twins were accepted, with identical public records and image digests to their genuine partners. These artificial cases establish a limitation. They do not estimate real-world frequency. Keep motion disabled outside the simulation. No controller or launcher changes.

Run `python -m scripts.continual.roll_challenge --replay` to score. Omit the flag to regenerate. Full run 227.80 Python CPU seconds.
