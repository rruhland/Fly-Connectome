# CL1624 · Learning to recognize the hand from the pause

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/swept_support.py) · [Images](../../scripts/continual/swept_support_images.py) · [Grading](../../scripts/continual/swept_support_score.py) · [Results](results.json) · [Tests](../../tests/test_swept_support.py)

**A hand model learned during the pause kept nine of sixteen timely Ready signals and cut wrong signals from 52 to nine.** The fixed-color check kept six with nine wrong. Neither is adequate for use on the arm. All checks were passive.

## Paired observation test

Each of eight seeds combines one of four lens arrangements, one of two sensor timing profiles, a camera roll, a textured background, independent sensor noise and one of four grip colors. All nine situations in one room have identical decoded image histories through the nominal start. Both cameras use irregular delivery and exposure integration. The wrist sensor is rotated at encoding. No motor acts. The scene is simplified. In particular, the hidden challenge removes the fingers while the object continues downward, and the near substitute is overlaid after decoding. The data are synthetic development cases.

Recreate the [pinned Ready observer](../cl1616_ready_gate/README.md) and [CL900 research guard](../cl900_support_relock/README.md) in parallel. At the exact side image producing each cue, examine independent evidence of support. Only a genuine release seen before its nominal crossing of the starting paddle plane is timely. An early cue before a release is a false cue. A release seen too late to help still counts as a cue. No label reaches the observer.

| Situation, eight each | Ready | Require displacement | Fixed direction | Learned | Research |
|---|---:|---:|---:|---:|---:|
| Timely ordinary | 8 | 5 | 3 | 5 | 3 |
| Timely withdrawal | 8 | 5 | 3 | 4 | 2 |
| Timely after lowering | 0 | 0 | 0 | 0 | 1 |
| All timely | 16 | 10 | 6 | 9 | 6 |
| Late | 0 | 0 | 0 | 0 | 6 |
| All wrong | 52 | 35 | 9 | 9 | 0 |

The learned rule excluded all eight premature lowerings, all pickups, seven constant carries, seven accelerating carries, seven with hidden support, and six partial supports. It retained all four near substitutions that produced Ready cues. The median time remaining was 57.7 ms among its timely signals. Adding this same check to the research cue left all six timely, six late and zero wrong unchanged. Neither result implies the behavior of the full physical software.

## Computation

Detect five steady consecutive marks with span less than .18 held radii. On each side of the ball learn a regularized linear discriminant from the average color difference and pooled covariance above and below the expected fingertip. Learn only from the current images. Normalize to project the lower sample to zero and the upper to one. Compare current appearance to the last stable frame over the band a moving hand would cover. A rise above .25 on either side counts as attachment. Require downward displacement of at least .60 radii and at least one valid upper strip above .60 occupancy. The fixed control uses the nominal finger and wall colors instead. Reversing the association kept one timely and six wrong. Applying only the learned veto retained 16 timely and 31 wrong. See [CL1625](../cl1625_release_window/README.md) on waiting for evidence, and [CL1632](../cl1632_earlier_reference/README.md) on reference timing.

Run `python -m scripts.continual.swept_support_images G` for G from 0 through 7 in the CL1616 environment with outputs absent. Then run `python -m scripts.continual.swept_support_score`. The eight room archives contain 2,010 side receipts, feature histories, public detections and pins. Total recorded CPU 146.29 seconds. The local observer alone took median 1.65 ms and p95 3.43 ms per frame by wall clock on shared compute, with a worst 81.85 ms. This excludes raw tracking and the two gate implementations.
