# CL1044 · The paddle usually reached lifting speed after the miss

[Protocol](PROTOCOL.md) · [Replay](../../scripts/continual/lift_window.py) · [Results](results.json)

**In all 14 failed third contacts after an active second, the paddle spent zero time above 50 mm/s during the preceding 33.3 ms. It passed that speed within the next 33.3 ms in 13 cases.** Nine of 14 accumulated less than 16.7 ms above threshold over the whole window. The three original wins lost by both CL1041 and CL1043 spent just 1.3, 3.3 and 6.7 ms above threshold before contact on 102928, 102930 and 102937. Each sustained it for the full next interval. Delaying the desired lift to match a better ball forecast risks losing these narrow wins.

Replay CL1012 nearest and CL1029 startup with the original commands, including each session's entire recovery and preparatory movement. Of 96 releases, 80 activated and 74 had an active second and a physical third. Use the actual mounted face and track normal speed at the same local point under the ball. At the event, agreement with logged normal speed was checked to 0.01 mm/s. Integrate substep intervals clipped to the window, counting total time above threshold. The separate medians need not sum.

| Third outcome | n | Median before, ms | Median after, ms | At least 16.7 ms total | Median speed at contact / peak, mm/s |
|---|---:|---:|---:|---:|---:|
| Active pair | 60 | 33.3 | 33.3 | 60 | 174 / 213 |
| Failed | 14 | 0 | 14.3 | 5 | −23 / 108 |
| Flexible lower rebound, pair | 5 | 6.7 | 33.3 | 5 | 121 / 218 |
| Flexible lower rebound, failed | 13 | 0 | 13.3 | 4 | −20 / 107 |

These times use evaluator data and include motion after impact. They describe the shape of realized movements. They cannot establish that an earlier movement would have intercepted the same ball, maintained direction or produced enough rise. A pair also requires 45 mm of rise on both hits. Investigate learning the onset and duration of usable lift from public body motion, separately from the observed time of arrival. Preserve the original wins.

Run `python -m scripts.continual.lift_window`. 36.83 Python CPU seconds excluding Node and retries correcting use of the bare gripper frame and JSON serialization.
