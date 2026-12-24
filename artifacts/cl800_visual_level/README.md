# CL800 · A level reference from free motion

[Protocol](PROTOCOL.md) · [Code](../../scripts/continual/visual_level.py) · [Records](results.json)

**The first estimate missed the screen by one release.** On 32 later simulated drops, the mean absolute error before a new release fell from 2.06° assuming a level mount to .65° using optical memory. Only 23/32 were within one degree against the required 24. On the four histories the counts were 7, 8, 0 and 8 of eight. Neutral mounts had .69° average error. Supplying the actual camera roll to the evaluator gave .16° on average. The preceding tool estimate gave 4.03°, as the tool changed frequently. No movement decisions changed.

Use the first five stationary side images to find the angle of the [existing black ellipse](../../scripts/continual/desk_marks.py) along its major axis. Regenerate those exposures from rest and check original center and radius exactly. Measure the direction of gravity in each optical track by removing constant and linear motion in time from both coordinates. If the only remaining motion is acceleration along a common direction, the ratio of the residual cross product sum to vertical energy estimates its image slope. Retain only these two sums. With upward-positive observed height, subtract the arctangent of this slope from the ellipse's downward-positive angle. Use no extrinsics, angle labels or impact events. Assumes a stationary camera, visible circular blade and weak perspective.

All 36 [CL798](../cl798_unseen_mount/README.md) drops included. Three presentations of each release with changed angle limit independence. The initial offers had no pre-release reference. The initial segment of 79807 included both the stationary hand and lateral motion after release. That segment dominated the history and gave 8.80° vs the modeled 6°. Its next flight gave 6.29°. [CL801](../cl801_gravity_memory/README.md) tests using only motion after an observed rebound on unfamiliar rigs. About 5.08 Python CPU seconds for initial scoring excluding Node. The rerender now shares a replay process when one is available.

## Reproduce

Use the [CL775 environment](../cl775_launch_energy/README.md) and the committed source records from earlier studies. Run from the repository root.

```sh
python -m scripts.continual.visual_level
python -m pytest -q tests/test_visual_level.py
```
