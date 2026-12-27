# CL1770 · Can the blade absorb a change in rebound energy?

**Keep the original motor.** A correction learned to reduce the spread in return time lost eight powered lifts across 88 later attempts. Four lost openings account for nine of ten displaced powers. Two other attempts gained one power each.

[Plan](PROTOCOL.md) · [Practice](../../scripts/continual/bounce_alternative.py) · [Fit](fit.json) · [Reissue](../../scripts/continual/bounce_alternative_score.py) · [Records](results.json.gz) · [Observer follow-up](OBSERVER.md) · [Tests](../../tests/test_bounce_alternative.py) · [Hashes](files.sha256)

## What a faster bounce changes

A stronger rebound from the first free contact can bring the ball back both later and faster. A rising blade that slows near impact can counter that extra energy. [Sternad, Duarte, Katsumata and Schaal](https://doi.org/10.1103/PhysRevE.63.011902) analyzed a repeating vertical orbit and observed human behavior moving toward negative racket acceleration at impact. Their experiments do not establish the stability of this angled, flexible arm. [CL948](../cl948_impact_slope/README.md) asked for deceleration but usually produced acceleration. Here practice rewards the timing effect of the actual movement.

Use the [CL1760](../cl1760_strike_revision/README.md) optical histories. Change the ball's vertical velocity once, immediately after free contact, by −50, 0 or +50 mm/s. Reissue the same commands across these three mechanical cases. Keep subsequent impacts unmodified. At contact two estimate an equal-height return as the physical time plus twice the outgoing vertical speed divided by gravity. Take the range over the three cases, including the middle one. This quantity is defined even if the next crossing is outside the blade. Measure actual crossing times separately.

Practice on the earlier 72 attempts. Each direct feedback law can change the shoulder, elbow and wrist flexion rates using current estimated joint response, issued and sensed rate, and tracking error. Two overlapping weights vary smoothly with public predicted time until return. The existing safety checks, limits and expiry remain intact. Compare two matched searches, each evaluating 51 proposals per round for 16 rounds, with no backpropagation. Both reward powered lifts under all three disturbances and price displaced wins, motion cost and large gains. One adds a penalty for return spread, capped at 60 ms and maximal on a failed opening. The other omits that term. Both ended at 92 powers versus 91 original in practice.

## Later attempts on archived images

Count consecutive pre-expiry impacts from physical contact two with blade speed above 50 mm/s and at least 45 or 50 mm of rise. The two minima sum the worst count **within each offer**, separately over the three speeds and 13 clock shifts within ±10 ms. Arm updates receive each motor's own encoders. The images and expiry are recorded. This comparison can reject the correction. It does not demonstrate play on changed visual histories.

| Feedback | Powers 45 / 50 mm | Reached 1 / 2 / 3 | Velocity minima | Clock minima | Rapid pitch turns issued / measured |
|---|---:|---:|---:|---:|---:|
| Original | 107 / 99 | 74 / 28 / 5 | 89 / 85 | 91 / 90 | 64 / 62 |
| Timing correction | 99 / 93 | 71 / 25 / 3 | 82 / 78 | 85 / 79 | 64 / 64 |
| Score alone | 101 / 94 | 72 / 26 / 3 | 86 / 82 | 90 / 87 | 54 / 58 |
| Original frozen after Ready | 106 / 98 | 74 / 28 / 4 | 83 / 81 | 85 / 84 | 58 / 66 |
| Timing frozen | 100 / 92 | 73 / 26 / 1 | 81 / 77 | 83 / 78 | 64 / 57 |
| Score frozen | 100 / 94 | 73 / 24 / 3 | 81 / 79 | 88 / 84 | 55 / 53 |

Median one. No fourth or eighth power. Two of 88 attempts stayed inactive. On 28 first offers the three updating motors scored 31 / 27 / 31. The correction changed 84 attempts. On all five axes measured speed fell from 18.63 to 18.45°/s, jerk per speed rose from 485 to 494 s⁻², and peak half-second travel after expiry remained 3.89° including simulated continuation.

All 88 attempts reached contact two across the velocity changes. On 62 where all three active motors earned a powered opening at every velocity, the time range entering contact two averaged 17.15 / 17.27 / 17.31 ms. The equal-height return ranges were 29.26 / 28.18 / 28.94 ms. **The correction narrowed the range by 3.7% versus original and 2.6% versus matched practice**, missing both 10% targets. Contraction relative to the incoming range occurred on 8 / 12 / 10 of 62. The impact speed slope across the endpoints was negative in 25 / 30 / 27 cases. On 51 with physical contact three throughout, actual time ranges were 30.43 / 29.77 / 30.66 ms.

![Blade speeds, rise and run length on all five losses](losses.svg)

[Chart source](../../scripts/continual/bounce_alternative_plot.py). Each of these physical impacts still sent the ball up at least 78 mm. On 175028 the corrected speed was 49.943 mm/s. The threshold is strict. The score loss measures failure to maintain powered lift and cannot be interpreted as ten missing physical contacts. Do not tune against these examples.

## Does the original motor benefit from updates during a first attempt?

On the archived films the original active arm estimator beat freezing after Ready by six powers on each of two sensitivity tests. Both comparisons had zero losses. This unexpected finding led to a [separate prespecified test](OBSERVER.md). Use two new sets of 20 simulated installations with the earlier controller. Each player receives its own freshly rendered visual feedback from the same starting conditions. Both begin with a table prior conditioned on 60 public preparation readings. Only the active player updates that arm model from encoder motion during the attempt.

[Setups](../../scripts/continual/bounce_alternative_trial.py) · [Verification](../../scripts/continual/bounce_alternative_observer.py) · [Scoring](../../scripts/continual/bounce_alternative_summary.py) · [Results](observer.json) · [Crossed replay](../../scripts/continual/bounce_alternative_cross.py) · [Crossed results](cross.json.gz)

Each pair lists updating / frozen. Only nominal play has responsive cameras. The stress tests change the ball physically under each player's actual commands.

| Joint response | Nominal 45 | Nominal 50 | Velocity 45 | Velocity 50 | Clock 45 | Clock 50 |
|---|---:|---:|---:|---:|---:|---:|
| Similar delays | 22 / 23 | 21 / 22 | 22 / 23 | 21 / 21 | 22 / 23 | 21 / 22 |
| Mixed delays and second mode | 26 / 26 | 25 / 25 | 25 / 24 | 25 / 24 | 25 / 25 | 24 / 25 |
| All 40 | 48 / 49 | 46 / 47 | 47 / 47 | 46 / 45 | 47 / 48 | 45 / 47 |

The 45 mm velocity comparison gained one power and lost one, preserving all openings. Removing the largest positive difference leaves -1 versus the required +2. Nominal play lost one power with all openings preserved. Reached one, two, three, four and eight on 34 / 13 / 1 / 0 / 0 attempts updating and 34 / 13 / 2 / 0 / 0 frozen. Medians 1.0 / 1.0. The four paired unlaunched holds stayed inactive. Both motors activated on 38 of 40 releases. Each of those 38 had a changed command and subsequently different optical observations. Reissued commands matched the original logs, and simulated contact records agreed within 10⁻⁷ SI.

**The archival advantage did not reproduce.** On 177002 the third attempted lift met the blade 13.3 ms later with arm updates. Speed fell from 148 to 20 mm/s. On 177041 updating preserved a third lift under rebound-speed variation but lost it under clock shifts. Distinguish these two error sources when learning to preserve the next lift. One updating run was still active at the time limit. Half-second stopping histories required simulated extension on four active and six frozen trials.

Over 37.40 s of matched five-axis movement, rapid turns issued / measured were 29 / 19 updating and 32 / 26 frozen. Measured speed was 19.32 / 19.46°/s and jerk per speed 473.3 / 475.2 s⁻². Peak simulated travel over 500 ms after expiry was 2.25 / 2.26°. These simulated tails cannot establish physical stopping distance.

An [additional diagnostic](CROSS.md) crossed both arm update rules with each visual history and its base, roll and expiry. In order of history then update rule, active first in each, the four nominal 45 mm totals were 48 / 49 / 48 / 49. The corresponding velocity minima were 47 / 47 / 47 / 47. The first and fourth numbers give the actual camera-feedback pair. The other combinations hold a recorded history under different pitch commands. Exchanging histories changed none of the 40 paired score differences in any of the six columns.

Development simulation with prior bounce practice. No physical trial, new hardware settings, task retention or qualification. No change to the standard players. Recorded study cost 743.09 CPU seconds including fit, scoring, camera runs, verification and crossed replay, excluding tests, plotting and inspection.

## Reproduction

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) in a separate copy with the CL1770 plans and prior studies intact and generated CL1770 outputs absent. Use one numerical thread. The first two commands fit and evaluate the rejected correction. The separate [observer test](OBSERVER.md) only uses the unmodified feedback law and initial model. [Crossed replay](CROSS.md) fixes each of the two histories in turn. Timings and dependent hashes can change.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
.venv/bin/python -m scripts.continual.bounce_alternative
.venv/bin/python -m scripts.continual.bounce_alternative_score
.venv/bin/python -m scripts.continual.bounce_alternative_plot
.venv/bin/python -m scripts.continual.bounce_alternative_trial 0 4
.venv/bin/python -m scripts.continual.bounce_alternative_trial 4 44
for i in 0 4 8 12 16 20 24 28 32 36 40; do
    .venv/bin/python -m scripts.continual.bounce_alternative_observer "$i" "$((i+4))"
done
.venv/bin/python -m scripts.continual.bounce_alternative_summary
.venv/bin/python -m scripts.continual.bounce_alternative_cross
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_bounce_alternative.py
```
