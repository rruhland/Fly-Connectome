# CL1858 · How much movement is still coming?

**Estimating pending motion before an unexpected stop reduced travel on both new panels.** Over the next 500 ms the simulated arm moved 10.665 → 10.213 counts on mixed arms and 12.920 → 12.319 with added compliance. Those comparisons use [CL1854](../cl1854_body_practice/README.md) as the starting motor. Earlier tracking gains over raw requests mostly survived. Learning during the current movement did not reliably beat freezing on repeats. The monitor missed 25 of 60 large movements with compliance. Keep the existing players and independent stops.

[Download the offline numeric reader](travel-reader.pyz) · [Instructions and limits](START.md) · [Public Desk comparison](#earlier-physical-records)

![Predicted and actual travel after unseen stop times. The dotted margin recovers many misses at a cost in false alarms.](travel.png)

## A control decision before the stop

Use the same three pitch axes, current request and integer encoder history as CL1854. The learned library of 256 simulated arms estimates how much each earlier command still has to move the arm. For each axis sum the estimated response yet to arrive from issued increments, including the unavoidable deceleration if the next request is zero. Estimate the same quantity on the bounded raw request stream under this body's current model. When an active proposed step adds to a pending displacement larger than any raw axis, reduce the step by the excess divided by the estimated gain, rounded to counts. Preserve mandatory braking and the earlier one-read brake on stationary requests.

All controllers received their own subsequent encoders. Each exercise started at rest after separate preparation on the current simulated body using a recorded ordinary Ready command stream. The actor had no access to future requests, stop time, task identity or physical parameters. No gradient, search or extra probing. Earlier body practice used scaled table motions. Tracking requests are independent of ball outcomes. This experiment scores neither a return nor a bounce.

The [pilot](PROTOCOL.md) recreated all 192 movements from CL1854's final brake comparison, including the original commands and positions. First-five tracking error was 1.683 vs raw 1.845 and earlier 1.675 counts. Travel was 14.188 vs raw 14.041 and earlier 15.148. This passed the pilot criteria. No parameter search followed.

## Previously unseen interruptions

Each new panel has 24 independent histories of eight movements. Alternate held table segments and generic paths toward changing goals. Within each history, switch bodies without announcement and later restore the original. Mix fast and slow joints within each arm. Stop after 6–15 reads at 30 Hz, with eight different lengths per history. The earlier stop after 16 reads never occurs. The second panel adds a separate delayed, oscillating component to 18–38% of each joint's observed response. This is an artificial stress case. Its compliance is visible in encoders. It cannot address unseen blade motion.

Mean absolute position error in counts against the nominal practice arm following the raw requests. Each movement receives equal weight, including all 15 stationary requests. Reset forgets earlier movements. Frozen retains the prepared response during the movement while learning for future movements. Latest remembers only the previous movement. Repeats include the second movement.

| Panel and window | n | Raw | CL1854 | Pending | Reset | Frozen | Latest |
|---|---:|---:|---:|---:|---:|---:|---:|
| Mixed first use | 24 | 1.820 | 1.706 | 1.674 | 1.674 | 1.770 | 1.674 |
| Second task | 24 | 1.842 | 1.698 | 1.741 | 1.726 | 1.790 | 1.741 |
| First switch | 24 | 2.210 | 2.239 | 2.121 | 2.131 | 2.139 | 2.113 |
| Restoration | 24 | 1.781 | 1.732 | 1.700 | 1.766 | 1.661 | 1.766 |
| Repeats | 84 | 1.982 | 1.815 | 1.813 | 1.842 | 1.825 | 1.793 |
| All mixed | 192 | 1.944 | 1.843 | 1.803 | 1.845 | 1.828 | 1.824 |
| Compliant first use | 24 | 2.074 | 2.114 | 2.026 | 2.026 | 2.079 | 2.026 |
| Second task | 24 | 2.215 | 2.175 | 2.164 | 2.265 | 2.117 | 2.164 |
| First switch | 24 | 2.006 | 2.025 | 1.955 | 1.909 | 2.009 | 1.954 |
| Restoration | 24 | 2.077 | 2.114 | 2.116 | 2.171 | 2.118 | 2.194 |
| Repeats | 84 | 2.149 | 2.071 | 2.031 | 2.075 | 1.995 | 2.013 |
| All compliant | 192 | 2.095 | 2.063 | 2.028 | 2.053 | 2.031 | 2.045 |

**What improved.** First-five errors were 1.710 → 1.564 and 1.940 → 1.791 vs raw. CL1854 did slightly better at 1.556 and 1.775. The new actor's improvement over CL1854 was concentrated in the hold (1.687 → 1.602 and 1.819 → 1.747). Active errors rose from 2.058 to 2.087 and 2.410 to 2.425. At the threshold of two counts mean error, gains and displaced successes vs raw were 15 and eight on mixed, 17 and six with compliance. Whole error improved in 20/24 and 16/24 histories. Total command sequences differed from CL1854 on 143 and 138 movements, including three and zero first commands. Differences can persist from a changed earlier movement.

**What memory earned.** Minimum repeat advantages over reset after omitting any one history were .010 and .032. Against freezing they were −.006 and −.042. Restoration beat latest after every omission by at least .053 and .052. The advantage after exactly one prior movement vs reset failed on mixed arms. Skipping preparation scored 1.781 and 2.012 on repeats. This does not establish consistent value for every source of learning.

| Raw → pending error | Mixed | Compliant |
|---|---:|---:|
| Table requests | 1.624 → 1.484 | 1.610 → 1.524 |
| Generic goals | 2.264 → 2.123 | 2.579 → 2.531 |
| Stop after 6–10 reads | 1.709 → 1.522 | 1.885 → 1.860 |
| Stop after 11–15 reads | 2.160 → 2.062 | 2.318 → 2.206 |
| Preparation travel ≤2 counts | 1.923 → 1.844 | 2.247 → 2.314 |

Using only the nominal body for the new limit scored 1.867 and 2.066. Rotating its joint estimates scored 1.884 and 2.035. The fully fixed population scored 1.954 and 2.140. Narrow practice scored 1.910 and 2.059, generic practice 1.809 and 2.028. Changing the timing without the travel gain correction scored 1.875 and 2.040. The intervention benefits from learning which body response applies, with little evidence of dependence on table-specific practice.

## What kept moving

Speed is RMS degrees/s. Jerk is divided by RMS speed in s⁻². Count a rapid turn on a second reversal within three reads, skipping speeds ≤3°/s while retaining elapsed time. Onset is the first interval that exceeds this speed on any axis. If none qualifies during active requests assign one beyond that window. Travel is the maximum across axes of cumulative absolute movement in counts over 500 ms from the last active receipt. Overshoot is the largest excursion beyond the initial-to-final range. Settling is time to remain within half a count of the observed endpoint through this window. The arm can still move afterward.

| Motion | Speed | Jerk | Rapid turns | Onset | Travel | Worst travel | Overshoot | Settle ms |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Mixed raw | 6.823 | 425 | 6 | 2.745 | 10.322 | 42.53 | 1.038 | 202 |
| Mixed CL1854 | 6.737 | 394 | 5 | 2.964 | 10.665 | 38.79 | 1.018 | 208 |
| Mixed pending | 6.623 | 398 | 5 | 2.979 | 10.213 | 38.46 | .969 | 207 |
| Compliant raw | 6.663 | 327 | 4 | 2.797 | 12.238 | 46.10 | 1.524 | 264 |
| Compliant CL1854 | 6.662 | 304 | 3 | 3.031 | 12.920 | 49.38 | 1.555 | 268 |
| Compliant pending | 6.533 | 304 | 2 | 3.042 | 12.319 | 45.89 | 1.487 | 265 |

Pending reduced motion after the request vs CL1854 in 22/24 and 21/24 histories. The smallest benefits omitting one history were .399 and .575 counts. The nominal trim left 10.360 and 12.556 counts. The learned trim beat these by at least .117 and .204 after omissions. It still exceeded raw travel with added compliance. Two and four pending movements never crossed the measured speed threshold before interruption vs one and three raw. Distance to the final nominal position at 100 ms was 2.114 and 2.345 vs raw 2.086 and 2.191. At 500 ms it was 1.290 and 1.418 vs 1.496 and 1.513.

Issued speed vs raw fell 8.174 → 7.914 and 8.264 → 8.016. Normalized jerk fell 830 → 798 and 811 → 778. Rapid turns fell 15 → 10 and 13 → 7. The brake itself issued **more** travel, .964 → 1.708 and .854 → 1.656 counts. All commands stayed within 34 counts of origin, eight counts per read, four change of step and CL1854's cumulative squared-speed limit. No additional command after the first stationary interval. Independent command replay reproduced encoder receipts. A separate transition matrix also reproduced the new compliant output.

## Can the monitor warn before the stop?

At every write predict the maximum absolute travel across joints if the reference now holds. Convolve the already issued increments and estimated brake with the inferred impulse. Compare at the last active write only. The monitors share the same issued prefix and brake estimate. They differ in the response used to forecast travel. The estimate does not authorize movement or affect commands.

| Mean forecast error in counts | Learned | Nominal | Population |
|---|---:|---:|---:|
| Mixed continuous | 1.893 | 3.461 | 3.680 |
| Mixed encoders | 2.066 | 3.516 | 3.764 |
| Compliant continuous | 3.269 | 5.319 | 5.555 |
| Compliant encoders | 3.363 | 5.360 | 5.586 |

The error reduction survived every single-history omission by at least 35% across these comparisons. But the learned monitor underestimated continuous travel by 1.566 and 3.087 counts on average. The worst absolute misses were 11.62 and 21.46 counts. Above 15 counts of actual travel it missed 15/41 and 25/60. Adding 5.218 counts from the 90th percentile of pilot encoder residuals left one and two misses, with 25/151 and 25/132 false alarms. The first panel informed the [warning challenge](CHALLENGE.md). The independent compliant panel failed its 10% maximum false-positive criterion. Do not use this monitor as a safety check.

## Earlier physical records

A separate [offline reader](START.md) uses the earlier [CL1849](../cl1849_response_library/README.md) public Desk 41–58 archive. No preparation or new action. It predicts cumulative encoder travel starting **before** the response to each write, assuming that command holds. Select the final changed write only during grading. Times between real receipts vary. This is a different horizon from the post-request simulation. None of these records supports the full half-second test.

| Recorded receipts | n | Carry | Reset | Fixed broad | Nominal | Last speed | Zero |
|---|---:|---:|---:|---:|---:|---:|---:|
| One | 18 | 1.235 | 1.236 | 1.004 | 1.116 | 2.333 | 3.111 |
| Three | 16 | 1.770 | 1.935 | 1.902 | 2.485 | 7.125 | 5.750 |
| Eight | 3 | 3.442 | 3.839 | 5.438 | 5.555 | 26.000 | 8.667 |

Three reads exclude 45 and 55. The first error was 2.553 counts vs 2.812 fixed and 1.000 predicting zero. On seven later movements 51–58, carry scored 1.253 vs reset 1.287 and fixed 1.334. At three reads the minimum advantage after removing any single movement was .038 vs reset and .030 vs fixed. Eight reads were available only on 52, 54 and 56. Existing observations cannot establish physical transfer of the controller. The packaged reader contains only synthetic practice weights and source code, tested separately on a synthetic example.

## Reproduction

[First protocol](PROTOCOL.md) · [Pinned sources](sources.json) · [Pilot](pilot.json.gz) · [Test](test.json.gz) · [Summary](summary.json) · [Challenge protocol](CHALLENGE.md) · [Challenge pins](challenge_sources.json) · [Challenge](challenge.json.gz) · [Audit](audit.json) · [Checksums](files.sha256)

[Control](../../scripts/continual/movement_horizon.py) · [Scoring](../../scripts/continual/movement_horizon_score.py) · [Independent dynamics](../../scripts/continual/movement_horizon_challenge.py) · [Reader](../../scripts/continual/movement_horizon_reader.py) · [Tests](../../tests/test_movement_horizon.py)

Verify with `sha256sum -c artifacts/cl1858_movement_horizon/files.sha256` from the repository root. To regenerate, use the CL1854 environment in a separate copy, retaining all Markdown and both source manifest JSON files. The remaining outputs must be absent. Run in order because the challenge pins the earlier results. The three trial runs used 27.94, 46.37 and 41.28 CPU seconds. Including scoring, packaging, the chart and the final 11 passing tests, 126.25 CPU seconds excluding development checks.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m scripts.continual.movement_horizon_trials pilot
.venv/bin/python -m scripts.continual.movement_horizon_trials test
.venv/bin/python -m scripts.continual.movement_horizon_score
.venv/bin/python -m scripts.continual.movement_horizon_challenge
.venv/bin/python -m scripts.continual.movement_horizon_audit
.venv/bin/python -m scripts.continual.movement_horizon_package
.venv/bin/python -m scripts.continual.movement_horizon_plot
.venv/bin/python -m pytest -q tests/test_movement_horizon.py
```
