# CL1082 · Short rebounds exposed a failure before the second strike

[Protocol](PROTOCOL.md) · [Simulation](../../scripts/continual/short_desk.py) · [Replay](../../scripts/continual/short_desk_score.py) · [Results](results.json) · [Tests](../../tests/test_desk_coverage.py)

**Zero active hits on all 16 offers at the two lowest rebound coefficients.** Reuse the CL1080 releases and camera configurations. Challenge the continuing CL1072 motor with an unknown persistent positive mounting angle per session, 2.5° to 4°, and unannounced changes in ball response from first contact. Each level lasts two attempts. Compare storing actual measured flight corrections alongside the wrist view (local) with storing the previous estimate on the same learning opportunities (shadow). Both players estimate the initial orientation, adapt to the body and use supervised drops with passive first contact. Uninterrupted actuator histories include one empty startup, eight offers and a held descent per session.

| Rebound assumption | Starts / 8 | Active seconds | Pairs local / shadow | Total active local / shadow |
|---|---:|---:|---:|---:|
| .45 | 5 | 0 | 0 / 0 | 0 / 0 |
| .53 | 8 | 0 | 0 / 0 | 0 / 0 |
| .61 | 6 | 1 | 0 / 0 | 1 / 1 |
| .69 | 7 | 7 | 2 / 1 | 9 / 8 |

Both players had one active hit across four first offers, six missed starts, a median longest run of zero, two flagged preparations and no early or held activations. Neither reached through fourth. The local learner gained 108015 with no pair losses. Removing that launch erased the gain. On 21 later launches with comparable low points, mean absolute drift improved from .712 to .694 held ball radii. Mean absolute tilt across later offers improved from .898° to .887°. Rapid turns fell from 1.97/s to 1.66/s while measured jerk per speed rose from 797 to 827 and issued from 1427 to 1479 per second squared. This passes the exploratory screen, with little evidence of a robust advantage.

## How closely do the flights resemble recorded activations?

[CL1081](../cl1081_desk_coverage/README.md) found a 304 ms median low-to-low interval on CL1080. Under the new conditions both players showed 224 ms, matching Desk 65. Median rise was 2.15 vs 2.19 ball radii on the desk. Signed drift remained much smaller at +.56 local and +.58 shadow vs +2.41 recorded. Both had 24 usable landmark pairs including 20 with positive drift. At the joint timing, rise and drift tolerance two desk activations matched local and four matched shadow, with six distinct simulated episodes per player. Only one of those six earned an active hit in either player. Doubling tolerances covered all eight records. The stricter adjacent-frame test preserved both counts.

The challenge uses the direction of the desk mismatch to choose stress conditions. These parameters are hypothetical and movement of the historical real player differed. Changing tilt and rebound together prevents attributing the difference to either alone. The opening motor still assumes .8 rebound. [CL1083](../cl1083_ball_law/README.md) tests carrying this observation forward.

Run `python -m scripts.continual.native_batch short_desk 0 1 2 3` and `python -m scripts.continual.short_desk_score` in a scratch checkout. Python CPU 300.01 s generation and 79.10 s verification excluding Node.
