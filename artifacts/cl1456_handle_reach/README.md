# CL1456 · Can the paddle reach a spinning ball after seeing the rebound?

[Protocol](PROTOCOL.md) · [Practice and readout](../../scripts/continual/handle_reach.py) · [Fit](fit.json) · [Fork test](../../scripts/continual/handle_reach_score.py) · [Results](results.json) · [Follow-up](FOLLOWUP.md) · [Continuity test](../../scripts/continual/handle_continuity.py) · [Results](continuity.json)

**Reject for play.** The learned correction brought three missed second contacts inside the face and powered them. It displaced one earlier win. Both gains on the original surfaces vanished with a change of just −1 rad/s in initial x spin. The learned response preserved every factual opening score.

## Where the correction helped

Use 32 archived online starts each from [CL1434](../cl1434_lively_surface/README.md) and [CL1420](../cl1420_as_placed/README.md). These reuse releases. For a powered second require paddle speed above 50 mm/s and rise at least 45 mm. Compare with the same release and x spin reversed. Both signs must score for credit in the last column. The correction can differ between the two signs only after the rebound is seen.

| Surface and action | Factual second contacts | Factual powered | Gained / displaced | Reversed powered | Powered both signs |
|---|---:|---:|---:|---:|---:|
| Livelier original commands | 20 | 20 | 0 / 0 | 15 | 5 |
| Rigid tangent | 21 | 21 | 1 / 0 | 15 | 6 |
| Learned | 21 | 21 | 1 / 0 | 15 | 6 |
| Wrong direction | 18 | 18 | 0 / 2 | 14 | 2 |
| Lower rebound original commands | 26 | 17 | 0 / 0 | 10 | 5 |
| Rigid tangent | 27 | 18 | 1 / 0 | 12 | 7 |
| Learned | 28 | 18 | 2 / 1 | 11 | 7 |
| Wrong direction | 25 | 17 | 0 / 0 | 9 | 4 |

All first collisions were identical. The learned correction preserved the 4/4 and 2/4 factual opening powers in every camera condition. On lower rebound it improved the simulated reversal openings from one to two on the raw cue. The camera model for reversed spin shifts side marks by the change in outgoing lateral velocity times estimated elapsed flight. It preserves timing, noise, gaps and vertical marks, assumes 40 ms exposure age and ignores perspective change. The archived underlying motor proposals, other axes and expiry remain fixed throughout. This measures a possible intervention using archived signals. Online learning benefit, live camera feedback, later contacts and physical smoothness remain untested.

- The correction triggered on 11 of 12 and all six factual misses. Mean radius on the 16 and 13 edited releases fell from 89.71 to 84.23 mm and 76.53 to 74.22 mm. Even choosing among 27 saturated joint directions by outcome after the same pair of marks recovered just one and two misses with power. That menu ignores the 50 mm dead zone and gives each spin sign its own choice. This is a limited opportunity check.
- On 142031 the learned correction reduced radius from 76.69 to 67.55 mm on livelier material. On lower rebound it brought the same release further inside but cut rise from 58.85 to 41.39 mm. The two new lower-rebound wins on 142003 and 142004 landed at 75.958 and 75.813 mm, barely inside the 76 mm support radius.
- Mean squared change of issued pitch step increased from 15.77 to 17.50 and 14.79 to 16.19 counts². Rigid counter-rotation raised it to 18.82 and 16.96. Learned pitch travel averaged 117.69 vs 118.27 and 86.89 vs 85.61 counts per joint.

## Camera and spin challenges

| Lateral cue | Both signs powered, learned, livelier / lower | Factual powers lost, learned, livelier / lower |
|---|---:|---:|
| Raw | 6 / 7 | 0 / 1 |
| −10 mm bias | 6 / 7 | 0 / 0 |
| +10 mm bias | 7 / 6 | 0 / 1 |
| 90% scale, alternating ±2 mm | 5 / 6 | 0 / 0 |
| 110% scale, opposite alternating ±2 mm | 7 / 7 | 0 / 1 |

The original commands powered both signs on five releases per surface. Shrinking the lateral scale with jitter erased the livelier gain. Rigid counter-rotation lost a factual win on lower rebound under +10 mm and under enlarged scale. The follow-up required success for −1, 0 and +1 rad/s around each sign, six branches per release. The learned and rigid responses both scored six vs three on livelier material and five vs five on lower rebound. The lower-rebound rescues were too marginal to rely on.

## Method and checks

Wait for descent and the first rising side mark and the following mark during authorized movement. Estimate the time and lateral position of the return to the initial plane by local velocity and gravity. Apply zero correction up to 50 mm lateral offset and ramp to full by 76 mm. The rigid response opposes shoulder and wrist pitch to approximately preserve height. The learned response has three coefficients per pitch joint for direction, unsigned magnitude and direction times remaining time. The wrong direction control flips the signed terms. Decay the correction after predicted crossing. Respect both 34-count bounds, eight counts per update and the original stop.

Derivative-free search used 64 earlier CL1398 releases with independent spin and surface variation. Training used assisted noisy crossing estimates, including 155 eligible examples and 100 further practice draws for selection. Original, rigid and learned powered seconds there were 39, 38 and 42. No evaluation samples entered the fit. The CL1439 solver matched 548 historical contacts within 2.3 × 10⁻¹³.

The older CL1408 diagnostic normalizes its basis **on misses only** using the pre-tilt length. Practice retains this small coordinate error. Here the grader reads the exact radius used by the solver. On the 12 and six original misses the mean absolute discrepancies were .34 and .12 mm, with no changed classifications. Four misses in the saturation menu appeared inside by the old coordinates. The physical collision decisions were always correct.

From repository root run the following commands with the project Python environment. CPU fields include child processes. Reruns update timing and dependent hashes.

```sh
python -m scripts.continual.handle_reach
python -m scripts.continual.handle_reach_score
python -m scripts.continual.handle_continuity
python -m pytest -q tests/test_handle_reach.py tests/test_handle_continuity.py
```

Eight tests passed. Saved run CPU was 13.34 s for practice, 5.99 s for paired branches and 13.20 s for the continuity audit. Including a repeat fit for portable hashes, a failed diagnostic assertion, the first continuity run and both test passes adds approximately 35 s.
