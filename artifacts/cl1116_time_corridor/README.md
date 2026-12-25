# CL1116 · Most later rescue preparations conflict with previously successful strokes

[Protocol](PROTOCOL.md) · [Calculation](../../scripts/continual/time_corridor.py) · [Results](results.json) · [Tests](../../tests/test_time_corridor.py)

Use 224 original successful follow-ups and the 24 previously missed shots saved stably by starting at recovery in CL1115. Work backward from each successful reference five cycles before estimated impact to obtain allowable joint positions when the first inward packet arrives. Compare holding still with following one rate-limited trajectory indexed by elapsed time since the previous legal receipt. For original wins allow the recorded neutral pose even when a measured travel estimate is conservative.

For each joint, two required intervals conflict if their separation exceeds possible travel between their observation times. Pairwise compatibility suffices here because taking the maximum of rate-limited lower bounds and the minimum of upper bounds gives a feasible envelope. Select a largest compatible set of rescues protecting all earlier wins. Project neutral onto the envelope. Learn from CL909, then test CL914 on 89 prior wins and ten rescues. Updating adds constraints from earlier recorded wins only.

| Rate and preparation | Practice rescues of 14 | Frozen on later ten | Updated on later ten | Best with hindsight on later ten |
|---|---:|---:|---:|---:|
| Command cap, stationary | 11 | 1 | 1 | 8 |
| Command cap, elapsed time | 12 | 2 | 2 | 8 |
| Measured scale, stationary | 4 | 0 | 0 | 1 |
| Measured scale, elapsed time | 5 | 0 | 0 | 1 |

No later win lost reference compatibility. At the measured scale nine later rescue intervals conflict with at least one original win even allowing elapsed time. Conflicts involve the base on five, elbow on seven and roll on two. Counts overlap. The measured scale comes from historical five-cycle speeds and is an estimate, not a hard physical limit. This test ignores acceleration, motion before receipt and actual returns after rejoining. Stop this shared preparation approach. The large difference between the two assumed speed scales warrants testing physical execution before trusting any similar coverage claim.

Run `python -m scripts.continual.time_corridor`. Recorded CPU 3.07 s.
