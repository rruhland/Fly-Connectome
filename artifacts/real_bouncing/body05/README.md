# Body 05 · Use motion history when the target changes

[Protocol](PROTOCOL.md) · [Aggregate](scores.json) ·
[Replay](../../../scripts/bouncing/retarget_score.py) ·
[Model](../../../scripts/continual/bounce_servo.py)

The history model more than halved 125 ms displacement error relative
to fitting the same prefix as isolated commands. Continued updating **failed**
the overall screen against a frozen copy. Retain the prediction features
and evaluate how to use them in a closed loop.

| Time | Axis readings | Online | Frozen | Cold | Reversed | Isolated | Velocity | Still |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 62.5 ms | 553 | .195 | .193 | .214 | .243 | .411 | .814 | .459 |
| 125 ms | 430 | .439 | .437 | .490 | .722 | 1.039 | 1.796 | 1.394 |

Mean absolute error in degrees, evaluated before training on each action.
At 125 ms online wins on pan, wrist flex and roll, loses on elbow and
shoulder lift. Opposite-side changes are harder (.544° vs .532° frozen
on 140 cases), with smaller errors on the other 290 (.388° vs .392°).
The first five average .111° online vs .112° frozen.

422 earlier actions produced 2,655 training examples. 164 later actions
had eligible readings. Windows overlap by 1.5 ms. Across both portions
75 axis readings contributed to both scores and entered learning once.
Each axis of a write shares the same start time. Errors are correlated.

The added inputs are displacement speed from the last sample to the current
profile start, its estimated braking distance, the earlier target relative
to the current joint and whether the goal crossed the current position.
Timing uses the host action start and sample health timestamps. Profile
start is sampled during acceptance, so velocity is approximate. Cartesian
routes may have multiple motor writes. Require exactly two checkpoints
and the logged profile goal matching the target on both sides of the
handoff. The old action must end in retargeting, and the next one must
start within 20 ms of its end. This log lacks independent write timestamps
and per-write readbacks. Treat it as evidence from historical controller
records, weaker than synchronized bus data. It cannot establish behavior
under constant-speed 30 Hz writes.

```
python -m scripts.bouncing.retarget_score <private-lelab-actions.jsonl>
python -m pytest -q tests/test_bounce_servo.py tests/test_bounce_retarget.py
```

The replay uses the 2026-11-06 transition to marked streams. Other days
are excluded. No credentials, raw logs or fitted parameters are required
by the test fixtures. Only the aggregate from this private log is published.
