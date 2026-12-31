# CL1943 · Learning arrival time from the first fall

**Keep the timing estimator for offline research. Reject the movement change.**
At the existing activation decision, a wrist observation plus a stationary
side view cut first collision error from **26.95 to 5.52 ms** on 29 active
slow-camera drops. Its correction came from 24 earlier simulated releases.
It failed to generalize to independent wrist delays. In the main mechanical
comparison it advanced an already early movement, costing eight previous
pairs and gaining one pair.

[Initial protocol](PROTOCOL.md) · [Timing](timing.json) ·
[Follow-up](LESSON.md) · [Learned offsets](lesson.json) ·
[Mechanical reissue](movement.json.gz) · [Challenge](CHALLENGE.md) ·
[Challenge results](challenge.json) · [Checksums](files.sha256)

## What the first fall teaches

At the last stable five-frame lock, measure the side gap between the ball
and blade centers. Subtract one radius. Convert apparent travel in each
camera to metres using its resting ball radius and a nominal 20 mm physical
radius. Assuming a release from rest, each downward displacement d predicts
an origin at image stamp minus 40 ms minus √(2d/g). Use the gravity
magnitude 9.684 m/s² from [CL666](../cl666_motion_frame/results.json).
Average origins in each camera with weights proportional to downward
distance. Ignore repeats and displacements under 0.14 radius. Add the
duration to fall the resting gap. The wrist estimate always needs the fixed
camera for the resting gap. Neither clock can prove that the ball is free.

The [first test](../../scripts/continual/descent_origin_score.py) failed.
On 70 activated releases from CL1909/1916/1925, equally combining the two
times averaged 22.25 ms late, worse on 67. Mean absolute error was 9.36 ms
for the player's incoming request, 23.47 ms always allowing 50 ms,
20.99 side only, 23.50 wrist and 21.57 reversing the adjustment. Removing
the last side mark from this estimator left earlier descent on all 70 and
raised combined error to 22.99 ms. Moving the wrist estimate ±16 ms gave
14.25 or 30.25 ms. Same release guard and existing decision in every test.

**Follow-up prompted by stable wrist error within setups.** Use each
completed film's first visible low and fit the intersection of the two
optical arcs around it. Estimate the side camera age from horizontal blade
motion against encoders with [CL1904](../cl1904_shaft_clock/README.md).
Subtract that age to express the low in motor time. Learn the difference
from the stored forecast, limited to ±60 ms. The average across all 24
CL1902 constant-law practice offers was −27.84 ms for wrist and −22.60 ms
for side. This offset includes errors in geometry, release and timing.
It is not an estimate of exposure age. No simulator label enters the
[lesson](../../scripts/continual/descent_origin_lesson.py).

## First collision error in ms

Use a frozen practice offset or give it weight one and add an equal
weight per earlier usable observation from this setup. Both updated
averages the two cameras after their corrections. The original is each
archived controller's own forecast. Keep all active predictions including
decisions after first contact. Use one law per identical arrival.

| Reused simulation | Active / offered | Original | Frozen wrist | Updated wrist | Updated side | Both updated |
|---|---:|---:|---:|---:|---:|---:|
| Main, 12 setups | 70/72 | 9.36 | 5.68 | 7.47 | 7.60 | 6.91 |
| First offer per setup | 11/12 | 9.23 | 4.40 | 4.40 | 9.16 | 5.11 |
| Later offers | 59/60 | 9.38 | 5.92 | 8.04 | 7.31 | 7.24 |
| CL1904 side delay changes and steady | 19/20 | 14.71 | 6.86 | 4.49 | 17.85 | 9.41 |
| CL1884 short | 22/24 | 9.29 | 6.43 | 6.37 | 6.73 | 4.98 |
| CL1421 slow | 29/32 | 26.95 | 5.52 | 6.52 | 10.69 | 6.27 |
| CL1036 independent clocks | 19/24 | 14.35 | 16.03 | 9.05 | 7.94 | 6.69 |

The frozen wrist estimate improved 47/70 main arrivals, including 9/11
first uses. Its mean advantage stayed at least 2.63 ms after omitting
any one setup. Median lead was only 28.33 ms. The 66 timely decisions
improved from 8.79 to 5.57 ms and the 28 with a full read remaining from
7.69 to 5.79 ms. Keeping the first local lesson gave 7.68 ms overall,
latest 9.08, cold with original until a lesson 9.41, using 40 ms instead
of observed shaft age 15.34. Perturbing the current wrist clock ±16 ms
after learning gave 9.43 or 22.89. The frozen advantage depends on the optics.

The last two panels were selected as a [separate challenge](../../scripts/continual/descent_origin_audit.py)
after seeing the main losses. Slow imagery at 48 ms improved on 26/29,
including all four first uses. On the 27 timely reads alone, 27.87 to
5.60 ms. Omitting any setup leaves at least 19.18 ms advantage. On CL1036
the original already used automatic moving calibration. The practice
offset alone lost, though the 16 timely decisions averaged 15.43 to
13.39 ms. Updating both cameras improved 16/19 there. On the eight CL1904
shifted offers, cold wrist averaged 3.25 ms vs 4.67 updated and 7.63
frozen. These observations support conditional calibration. They do not
establish a general benefit of carrying lessons. All 20 no-drop checks
stayed inactive by construction. Nothing here attempts earlier activation.

## Why the better initial estimate lost pairs

[Reissue](../../scripts/continual/descent_origin_replay.py) CL1908's
trained pitch rates with fresh encoder feedback and fixed optical films.
Move the initial phase by the estimated first arrival difference, limited
to half a 30 Hz read. Keep the initial incoming speed and rebound
assumption. Verify the original commands, arm readings, contacts and all
13 timing grades at both heights. Count CL1909 once and CL1916 and CL1925
under both laws, giving 120 offers with 117 active. No later lessons from a
different movement enter the action test. Measured turns cover five joints.

| Movement | Powers | Through 1 / 2 | Gained / lost powers | Floors 45 / 50 mm | Rapid measured | Speed °/s | Jerk / speed | 500 ms tail ° |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Rehearsal | 161 | 106 / 55 | 0 / 0 | 150 / 134 | 60 | 19.85 | 447 | .194 |
| Two raw origins | 160 | 105 / 55 | 5 / 6 | 150 / 133 | 53 | 20.46 | 430 | .176 |
| Side | 160 | 105 / 55 | 5 / 6 | 148 / 129 | 54 | 20.48 | 431 | .172 |
| Wrist | 161 | 106 / 55 | 6 / 6 | 146 / 133 | 51 | 20.41 | 432 | .185 |
| Fixed 50 ms | 159 | 104 / 55 | 5 / 7 | 148 / 128 | 52 | 20.49 | 430 | .179 |
| Reverse raw change | 154 | 107 / 47 | 2 / 9 | 145 / 129 | 80 | 18.95 | 476 | .205 |
| Frozen wrist correction | 155 | 107 / 48 | 2 / 8 | 145 / 136 | 63 | 19.66 | 456 | .198 |
| Reverse learned offset | 158 | 104 / 54 | 5 / 8 | 146 / 127 | 51 | 20.49 | 429 | .185 |

No triples and 77 rapid issued turns for every arm. First offers scored
27 original vs 26 frozen wrist. Weak openings stayed at one of twelve.
The correction changed 16 first writes and 112 before the second encounter.
Neither gain came from a change before first impact. The phase clock
targeted **second** contact, already 35.36 ms early on average. Its MAE
went from 35.88 to 40.43 ms against the original contacts and 39.44 ms
against the changed movement's contacts. Six lost pairs had third rises
under 45 mm and two lost the third contact entirely.

The sole new opening was 192507. Activation came 5 ms after first contact.
Changing the command at 233 ms increased the next rise from 44.7 to
47.4 mm on the constant law. Under the other law on the same arrival,
that change reduced the following rise from 51.6 to 43.3 mm and cost a
pair. A better first-impact timestamp cannot supply the new rebound law.

## Scope and reproduction

The [Desk 65 optical extract](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/optical.csv)
has three or four side rows per activation through the first active read
and wrist presence flags only. It lacks the stationary lock, wrist centers
and independent contact labels. No physical timing, safe release, real
play, table-only acquisition or retention claim. Treat all simulations as
development. Investigate coupling early timing to the visible rebound
and remaining pitch travel before trying another movement.

The JSON records include source hashes. The numeric tests recompute all
camera reports. A second independent invocation reproduced the entire
mechanical comparison exactly. From repository root in a separate checkout
with the prior artifacts and pinned historical git object present, run

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export PYTHONDONTWRITEBYTECODE=1 MUJOCO_GL=egl LP_NUM_THREADS=1
for part in score lesson replay audit
do
    taskset -c 3 .venv/bin/python -m scripts.continual.descent_origin_${part}
done
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_descent_origin.py
sha256sum --quiet -c artifacts/cl1943_descent_origin/files.sha256
```

About 57 CPU seconds including exploratory numeric checks, unsuccessful
runs, tests and full reissue verification. Historical generation excluded.
