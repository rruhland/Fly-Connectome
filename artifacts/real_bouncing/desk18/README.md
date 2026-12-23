# Desk 18 · Where does the first stroke lose time?

The only change to Ready is the [red paddle mask](../../../scripts/continual/bounce_desk.py).
All trials were offline. The [Desk 17](../desk17/README.md) learner, direct
30 Hz joint commands, release rule and saved motor memory are unchanged.
Repeated physical bounces remain unverified.

## Processing saved camera images

Two 256-entry lookup tables give the minimum red thresholds for each
green and blue value. Floor the original thresholds, clamp to [33,255],
take the greater and keep the original strict comparison. The result
matches the previous mask for **all 16,777,216** 8-bit BGR triples.
Blur, morphology, contour scoring and ellipse fitting are unchanged.

On 11 saved table images, one OpenCV thread, alternating order, one
warmup pass then 12 repeats of registration and two steady frames each,
we measured 396 frames per method. Raw blade, shape, registered ball,
blade, shape and transform matched exactly.

| Time in ms | Previous median | Previous p95 | Lookup median | Lookup p95 |
|---|---:|---:|---:|---:|
| Blade detection | 5.169 | 6.322 | 1.326 | 2.034 |
| Preview, ball, blade and scene | 8.739 | 13.185 | 4.663 | 9.129 |

These were held images. The measurement excludes disk, capture,
thread contention and display. It says nothing about a higher camera FPS.

## Replay independent camera clocks

The saved table streams had median/p95 gaps of 48/64 ms in the two
roughly 20 FPS runs and 32/48 ms with extra light at roughly 30 FPS.
The longer gaps recur. We sample a common ten-second window of table
and wrist host timestamps to preserve their relative phase and gaps.
We use these spacings as exposure schedules, with world updates at
300 Hz and additional simulated delivery delay. Actual exposure times
and USB lag are unknown. Only completed detections reach the controller.
Table and wrist processing costs have means of 9 and 1 ms and standard
deviations of 2.5 and 0.3 ms, with a 0.5 ms floor.

Numeric runs use projected marks. Rendered trials use the [Desk 14](../desk14/README.md)
table raster over a held room image with blur, lighting changes and
noisy wrist projections averaged over the shutter. The simulated hand
aims at the available ring with up to 32.5 mm of height error. Different
drive and grip profiles run at each frame rate. Their scores cannot
isolate the effect of frame rate. The evaluator alone knows release,
actuator lag and contact. Each policy sees the same initial conditions
and carries its own history across drives within each run.

An upward first hit requires paddle speed above 10 mm/s. A repeat with
return requires two active upward contacts producing rises of at least
45 mm each, then settling within 1.5° of home. Delays below are mean
time from simulated release to activation among triggers.

### Model the measured 4 ms saving

| 168 numeric drops | Up first | Returned | Repeats with return | First two after switches | Regular / transfer repeats |
|---|---:|---:|---:|---:|---:|
| Desk 17 | 107 | 161 | 57 | 12 | 23 / 34 |
| With lookup | 110 | 160 | 60 | 11 | 25 / 35 |
| Lookup and experimental timing | 114 | 160 | 67 | 10 | 28 / 39 |
| Frozen CL694 with lookup | 109 | 160 | 63 | 15 | 27 / 36 |
| Cold with lookup | 0 | 160 | 1 | 0 | 0 / 1 |
| Reset with lookup | 17 | 110 | 2 | 2 | 1 / 1 |
| Passive with lookup | 0 | 160 | 0 | 0 | 0 / 0 |

All triggered 164 times. Lookup alone moved mean activation from 129.0
to 126.1 ms. It gained 11 repeats and displaced eight previous wins.
Against frozen CL694 it gained two and lost five. These trials support
the value of the table motor prior. They show no reliable advantage for
the updating inverse over the frozen control.

| 55 rendered drops | Mean ms | Up first | Returned | Repeats with return | Regular / transfer repeats |
|---|---:|---:|---:|---:|---:|
| Desk 17 | 143.0 | 25 | 50 | 9 | 9 / 0 |
| With lookup | 140.4 | 25 | 50 | 9 | 9 / 0 |
| Lookup and experimental timing | 132.9 | 30 | 49 | 12 | 10 / 2 |
| Frozen CL694 with lookup | 140.4 | 25 | 50 | 10 | 10 / 0 |

All acquired 52 blades and triggered 51 times with no early triggers.
Lookup exchanged zero wins against Desk 17. On the 20 FPS transfer
subset, 18 of 20 activated and only five lifted in time. In 12 the
first target plus modeled queue delay already reached or exceeded the
time to contact. One more requested motion without achieving lift.
This diagnostic ignores acceleration and later target reversals.
Twelve of 20 ended off the edge. A faster mask alone cannot solve this.

### Separate bottlenecks on other seeds

| Hypothetical change | Numeric up / repeats (168) | Rendered up / repeats (62) |
|---|---:|---:|
| Desk 17 | 106 / 59 | 31 / 11 |
| 1 ms table processing | 117 / 62 | 31 / 12 |
| Up to 20 ms less drive lag | 116 / 60 | 35 / 17 |
| Up to 20 ms less camera delivery lag | 121 / 60 | 38 / 16 |
| Both lag reductions | 127 / 67 | 37 / 17 |
| Time idle reads to completed frames | 117 / 64 | 35 / 13 |

The drive retains a 10 ms base delay. Both lag reductions together
gained eight and lost two rendered repeats. These are sensitivity
tests. The physical drive has no measured 20 ms speedup.

## Experiments kept offline

* **Time idle reads to camera processing.** Estimate frame period and
  processing from up to nine completed observations, aim 6 ms after
  the next completion, and restore the usual cadence on activation.
  Idle intervals are bounded to 21–42 ms before rounding to simulation
  ticks. Encoder noise stays on the 30 Hz grid. On 144 numeric cases
  with recorded clocks, repeats moved from 48 to 49 with 14 gains
  and 13 losses. On 44 rendered cases they fell from 11 to 10. The
  later lookup result of 12 vs nine needs independent verification.
* **Accept a later wrist observation after a small table descent.**
  Across eight polling phases, the fastest version recovered one more
  of six selected saved drops (three vs two) and neither rule fired
  in three selected hand-carried windows. But on 160 simulated slow
  lowerings the original fired once, firm twice, pair 13, fast 55 and
  lead three times. Fast also fired twice during tremor. Its average
  activation on simulated falls improved from 123.1 to 113.8 ms but
  repeats stayed at 43/120 in the numeric pilot. We kept the existing
  release rule.

## Reproduction

Use the project Python and sibling Sandbox fixture. The archive and
clock runs need private `runs/ready/{observed,fall,litmarks}.jsonl`.
Regular 20 FPS uses fall, transfer uses observed and 30 FPS uses
litmarks. The archive uses a five-frame blade reference and an assumed
90 px radius for the selected [Desk 13](../desk13/README.md) windows.
Held RGB pairs stay local. The stress and phase commands can run
without those files.

```powershell
$env:OPENBLAS_NUM_THREADS='1'
$env:OMP_NUM_THREADS='1'
python -m pytest -q tests/test_bounce_witness.py
python -m scripts.bouncing.blade_speed --repeats 12
python -m scripts.bouncing.witness_score archive
python -m scripts.bouncing.witness_score stress --first 116000 --count 160
python -m scripts.bouncing.witness_score phase --first 116200 --count 6 --out runs/desk/phase116200.json
$bg = @(Get-ChildItem runs/visibility/held/*.npy | Sort-Object Name | Select-Object -ExpandProperty FullName)[9]
python -m scripts.bouncing.witness_score lookup --first 117700 --count 5 --transfer --fps 20 --background $bg --out runs/desk/lookup117700.json
```

For each pair add 100 to the first seed and use `--transfer` on the
second. Counts are per profile. Omit FPS for numeric runs. Rendered
runs used the tenth saved background in filename order. Omitting the
background generates a different room. In the result JSON `relative`
is the first candidate (firm, sync, sync, delivery, lookup respectively).

| Study | Numeric first / count | Rendered first | FPS in order | Counts in order |
|---|---|---|---|---|
| witness | 116000 / 5 | — | — | — |
| phase | 116200 / 6 | 116400 | 20, 30 | 4, 4 |
| trace | 116600 / 6 | 116800 | 30, 20 | 4, 4 |
| budget | 117000 / 7 | 117200 | 20, 30 | 6, 4 |
| lookup | 117400 / 7 | 117600 | 30, 20 | 5, 5 |
