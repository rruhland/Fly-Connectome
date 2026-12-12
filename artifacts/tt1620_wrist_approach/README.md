# TT1620 · Why did the wrist lose sight of the incoming ball?

A replay of [TT1570](../tt1570_moving_table/README.md) trial zero reproduced the RGB digest and joint history. From ticks 14–29, nine wrist images had no orange component and only one had an unclipped component of at least 12 pixels. Allowing the TT1265 oblique silhouette recovered six sightings. A lower area threshold alone cannot recover a fully hidden ball.

On this one development shot, rotating the wrist by +0.15, +0.30 or +0.45 rad preserved an oblique sighting on all 16 frames. Each enabled 14 stereo intersections using the original cameras. Opposite rotations of −0.15 and −0.30 rad yielded four and two oblique sightings. A change in viewpoint accounts for much of the loss. This experiment did not isolate the exact obstructing geometry.

Select +0.30 for the [held test](../tt1621_roll_transfer/README.md). The selection followed inspection of this shot, including its errors. The camera registration stays frozen. The [summary](summary.json) field `pixels` counts frames containing a nonempty detection. Each individual receipt stores per-frame area and the evaluator's separate native ball centers.

[Runner](../../scripts/experimental/tt1620_wrist_approach.py) · [Input and receipt hashes](summary.json)
