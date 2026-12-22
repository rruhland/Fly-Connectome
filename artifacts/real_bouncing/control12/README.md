# Control 12 · Earlier optical onset lost successful drops

[Protocol](PROTOCOL.md) · [Development](dev.json) · [Nominal](nominal.json) ·
[Load](load.json) · [Lag](lag.json)

The vertical descent estimate intersects the fixed camera's observed ray
with a vertical near the paddle. It checks apparent radius, velocity,
offset and pixel displacement. In this experiment it could start the
controller earlier than the stereo detector. It had no effect on the
subsequent reconstruction. On development seed 474 it gained 12 rises.
On 473 neither timing nor score changed.

| Controller | Nominal | Load | Lag | Total | First 1.5 s | 12–20 cm |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Competitive, original stereo onset | 35 | 29 | 22 | 86 | 41 | 47 |
| Competitive, extra fixed onset | 26 | 26 | 17 | 69 | 40 | 39 |
| CL694, extra onset | 27 | 26 | 25 | 78 | 41 | 39 |
| Frozen Goal, extra onset | 30 | 23 | 17 | 70 | 41 | 44 |
| Passive | 14 | 15 | 13 | 42 | 42 | 17 |
| Cold, extra onset | 33 | 20 | 19 | 72 | 42 | 26 |

The new trigger fired at 133 ms on every held seed. With stereo alone
the median was 200 ms and the latest 533 ms. A late detection may occur
after the first impact. No targets moved during the simulated stationary
prefix. Of the eight drops with earlier detection, three improved and
five lost rises. All three aggregate panel scores fell. The change
failed the screen. Six competitive trials expired under earlier onset,
five under stereo. The score counts qualified rises even when the blade
is still waiting. Detection time alone does not show task improvement.

Retain two descending stereo sightings for physical practice. Use the
alternative on saved traces to study latency. The largest normalized
step across the eight pre-existing stationary table windows was .201
radii, below the .30 image motion requirement. That checks only one
necessary condition. There is no ground truth for moving distractors or
physical impact timing.

Run `python -m scripts.bouncing.release_score dev nominal load lag` using
the [Control 07 environment](../control07/README.md). Practice v2 logs
now include aligned numeric marks and both lenses. The demo on 474
reconstructed 43 marks and verified 66 command exchanges. It measured
the alternative trigger 100 ms earlier. Replay starts downstream of
image segmentation and timing alignment. It has no motor access.

## Wall-clock software check

Run `python -m scripts.bouncing.bench_practice <demo-log>` with the path
printed by `practice --demo`. This uses the Sandbox in-memory bus and a
temporary log. It releases already aligned marks on a wall clock with
18 ms delivery. The bus immediately follows its targets, so these images
are independent of the new actions. Do not use this as a bounce score.

One run on this machine measured 1.14 / 1.70 / 1.82 ms for median, p95
and maximum time inside a cycle, excluding the camera worker, scheduling
wait, serial I/O and real servo response. All 68 exchanges and 43 optical
observations replayed. The output ended in a simulated hold after optical
expiry. Timing can change the sample and exchange counts.

This test revealed that the final read completed a previously issued
movement despite no subsequent write. Saving only commands missed 110
inverse updates on replay. New logs save terminal feedback separately.
The corrected run reproduced all 3,905 updates without adding a command.
