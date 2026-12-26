# CL1435 · An early revision helped when available, but usually arrived late on a second history

[Protocol](PROTOCOL.md) · [Reader and grading](../../scripts/continual/return_revision.py) · [Pinned results](results.json) · [Tests](../../tests/test_return_revision.py)

**Stop before a motor change.** A later-than-expected optical return generally indicated a faster arrival on the few timely examples. Removing room 3 from [CL1420](../cl1420_as_placed/README.md) reversed the gain. On [CL1419](../cl1419_untouched/README.md), a separate history, the public rule identified only 3 of 17 third contacts with sufficient warning. The optical estimate of speed already in the same packet had lower mean error than inferring speed from the change in time.

## At least two 30 Hz exchanges left according to both the camera and the grader

Each row covers 32 simulated drops in four rooms. CL1420 frozen uses the same offers with joint learning disabled. CL1419 uses disjoint seeds. Speed values are mean absolute errors in m/s on the timely subset, with downward positive. The final column gives mean absolute arrival error in ms.

| History | Timely / thirds | Initial | Signed | Reversed | Direct optical | Helped / hurt by signed | Initial → revised time |
|---|---:|---:|---:|---:|---:|---:|---:|
| CL1420 vision | 7 / 14 | .177 | .119 | .255 | .067 | 6 / 1 | 16.2 → 6.9 |
| CL1420 frozen | 4 / 12 | .216 | .111 | .322 | .037 | 4 / 0 | 10.2 → 12.0 |
| CL1419 vision | 3 / 17 | .209 | .133 | .285 | .029 | 3 / 0 | 18.5 → 9.0 |

The sign matched the speed residual on 6, 4 and 3 respectively. Five of the seven timely CL1420 vision returns came from room 3. Excluding it left two returns and **increased** signed error by .0066 m/s compared with initial. All timely returns followed a powered second strike. Among third contacts following a powered second, timely coverage was 7/11, 4/6 and 3/15. The four opening drops in each history produced two third contacts apiece, with 1, 1 and 0 timely revisions.

## What a public decision would see

Each history supplied 31 initial forecasts, including every actual third contact and 17, 19 and 14 predicted returns without contact. One drop in each history lacked a forecast. None of the twelve hold records produced one. The initial forecast led every actual third by at least three exchanges.

| History | Missing / late revisions on thirds | Publicly usable on thirds / on misses | All thirds, initial → signed → direct optical MAE (m/s) |
|---|---:|---:|---:|
| CL1420 vision | 1 / 6 | 7 / 1 | .294 → .265 → .238 |
| CL1420 frozen | 1 / 7 | 4 / 3 | .377 → .342 → .318 |
| CL1419 vision | 0 / 13 | 5 / 3 | .292 → .283 → .254 |

Use the initial speed when the public rule rejects a revision. CL1419 accepted two late updates with only 1.90 and 1.55 actual exchanges left and missed one of the four timely cues. Even accepting every truly early cue in hindsight would leave 13 third contacts without two exchanges of warning.

## Method and scope

The [motor](../../scripts/continual/next_flight.cjs) forecasts a period P in exchanges at the revised second crossing. Use 9.81P/60 as a simple equal-height estimate of incoming speed. At the first subsequent optical label for the next flight, add 9.81/2 times the change in predicted arrival time in seconds. Compare subtraction and the optical request's own speed. The read ends at that label. Decisions only use the public clock and archived player outputs.

Grade afterward using the [outgoing vertical velocity](../../scripts/continual/sliding_drop.py) and [gravity increments](../../scripts/continual/fast_impact.cpp) between contacts two and three. No targets exist for misses. The timing comparison cannot isolate actuator delay, contact height changes or camera errors. It measures no change in play. For another investigation, check whether earlier public images carry speed evidence before the optical label. Keep direct optical speed as a comparator.

Run from the repository root.

```sh
.venv/bin/python -m scripts.continual.return_revision
.venv/bin/python -m pytest -p no:cacheprovider -q tests/test_return_revision.py
```

The scoring pass used .617 CPU s and all four tests passed in 1.791 CPU s including process startup. An earlier 1.244 CPU s pass exposed incorrect fallback timing units in the all-returns report. Corrected that field and added a regression check. The primary comparisons and decision were unchanged.
