# CL846 · The arm sometimes reversed after the target stopped

[Registered protocol](PROTOCOL.md) · [Analysis](../../scripts/continual/clock_rebound.py) · [Replay](../../scripts/continual/clock_rebound.cjs) · [Scores and individual holds](results.json) · [Tests](../../tests/test_clock_rebound.py)

**Neither learned camera clock consistently reduced post-motion rebound.** On seven matched natural expiries the worst excursion fell with both learned clocks. Median excursion rose against both references. Carry also had more reversals. The apparent benefit changed when the same commands drove a quieter actuator.

## Common expiries

The controller stops updating after camera evidence expires. Start at the first stopped read, after verifying every issued reference stays fixed. Path sums lengths of successive five-joint displacements. Excursion is the largest distance any joint travels outside the span bounded by its first and final measured angle in the window. A monotone delayed approach can have large path with zero excursion. This detects movement back toward the endpoint, including an initial move in the opposite direction. It cannot establish equilibrium or overshoot relative to the requested angle. Count direction changes between speeds exceeding 3°/s in magnitude.

| Clock | 0–200 ms path | 200–500 ms path | Full path median / max | 500 ms excursion median / max | Shoulder / elbow reversals |
|---|---:|---:|---:|---:|---:|
| CL834 original | 1.229 | .133 | 1.393 / 2.309 | .096 / .288 | 3 / 1 |
| CL843 constant | 1.034 | .114 | 1.404 / 2.154 | .030 / .334 | 2 / 1 |
| CL844 local | 1.236 | .135 | 1.589 / 3.059 | .106 / .220 | 2 / 1 |
| CL844 carry | 1.227 | .074 | 1.517 / 2.459 | .098 / .226 | 3 / 2 |

Paths and excursions in degrees, medians unless marked. Reversals are totals across seven offers, zero on other axes. Against original, local reduced excursions on four and increased three. Carry reduced four, increased two and tied one. Against constant the respective counts were four/two/one and five/two/zero. The median of each arm and paired counts give different rankings here.

**83418** had the worst path on local and carry. Local reversed twice and carry three times. Their largest excursions were at the shoulder. On the same seed constant reached .334° at the elbow. **83413** supplied the largest late travel on every arm, .350–.370° during the final 300 ms. Among unmatched holds original 83411 reached .490° shoulder excursion and constant 83416 traveled .444° in the late window.

## Driven movement and decay

| Clock | Reference / measured path before last change ° | Measured speed °/s | Jerk per speed s⁻² | Reference / measured path before expiry ° | 500 ms from last change, path / excursion ° |
|---|---:|---:|---:|---:|---:|
| Original | 5.326 / 2.252 | 11.46 | 972 | 4.434 / 2.003 | 1.678 / .178 |
| Constant | 1.907 / 2.052 | 10.54 | 760 | 1.317 / 1.952 | 1.598 / .030 |
| Local | 4.793 / 2.029 | 10.39 | 772 | 3.958 / 1.952 | 1.908 / .114 |
| Carry | 3.504 / 2.645 | 13.87 | 693 | 2.475 / 2.650 | 1.675 / .114 |

Medians over the same offers. Speed and jerk refer to the 200 ms ending at the last changed reference. The interval before expiry also spans 200 ms. The last change usually preceded expiry by one 33 ms tick. Constant 83405 and 83409 were already holding for five and four ticks. Local 83405 held for three. Those differences and differing incoming speeds limit any attribution to settling alone. Anchoring at the last change reverses both learned comparisons with the original median excursion.

## Same commands under different responses

Replay the full preparation and play of each arm with CL835's actuator gains and fixed direction. All 96 assigned histories reproduce exactly. Without the repeated disturbance, median post-expiry excursions were .087/.020/.080/.031° in table order with 2/1/1/1 reversals. Keeping only the first trigger at either polarity gave the same hold results. Repetition at positive polarity gave .087/.053/.090/.061° with 5/3/6/5 reversals. Negative polarity gave .096/.028/.186/.126° with 3/3/4/6. One recorded shoulder, elbow and wrist waveform repeated in simulation can exaggerate late motion. Residual turns even without that waveform warrant synchronized measurements of the arm after the final write. These replays cannot identify the cause of an observed physical bounce.

All four arms had six waits and two misses each. Natural expiries numbered 9/9/8/7, leaving 7/7/8/9 activated histories still under control at the cutoff. Matched seeds were 83405, 83406, 83409, 83412, 83413, 83417 and 83418. Continue the last command for missing intervals only, including seven and three extra ticks on constant 83405 and 83409, five on local 83405 and eleven on carry 83405. Outside the common set constant and local 83402 required fourteen ticks. No new ball simulation or safety conclusion.

Use CL834, CL843 and CL844 records and the CL835 public Desk 65 object. One worker, 1.75 Python and 10.97 child CPU seconds. Three tests passed, including comparison to all nine original CL835 hold windows.

```sh
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m scripts.continual.clock_rebound
OPENBLAS_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_clock_rebound.py
```
