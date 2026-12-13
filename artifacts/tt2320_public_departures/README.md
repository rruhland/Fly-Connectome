# Can the learner tell which unsuccessful swing was better?

**Measured joint motion helped a practice teacher compare swings on the same incoming shot. Giving partial credit for near misses reduced one-attempt returns across shots.** Preserve the direct controller. These are historical simulations on the original table rig. None of the practice attempts count in a streak.

## What the live arm actually recorded

[TT2320](summary.json) reissued the original movements on the [TT2315](../tt2310_rapid_practice/README.md) approaches. The optical proxy uses the first saved outgoing packet to estimate landing distance from center and deviation from 4 m/s forward speed. Visible trajectories rank ahead of missing ones and ties receive half credit. This measures information surviving the live observation filter, which records outgoing packets above 0.85 m/s forward. The underlying images might contain more information.

| Original shots | Successful and tracked | Failed contacts with a track | Misses with a track |
|---|---:|---:|---:|
| Earlier low 14 | 3/3 | 3/10 | 0/1 |
| Rapid low 20 | 4/4 | 2/12 | 0/4 |
| Deep drill 43 | — | 9/39 | 0/4 |

The public joint readings matched the corresponding native control ticks on all 1,947 available comparisons, maximum difference below 5×10⁻¹⁴ rad. This validates the measured channels for the checks below. It does not guarantee the same tracking or precision on real hardware.

## Learning to grade an attempted stroke

[TT2321](../tt2321_body_samples/protocol.json) reconstructed 4,032 earlier movements on 14 incoming approaches and 1,512 evaluation movements on the other 63. The earlier movements are the three TT2310 practice conditions. The later movements come from the graded teacher in TT2314. Only the first six options per approach are fixed independently of the teacher's results. Additional practice movements depend on previous outcomes. These are correlated attempts within each approach.

[TT2322](../tt2322_body_grade/summary.json) fit randomized trees on earlier practice only. The desired value is one for legal returns and an exponential decay with TT1550 teacher cost on failures. At inference the inputs are the public camera forecast at onset and a four-sample window of joint readings around the expected strike time. TT1065 converts these into paddle geometry. The forecast estimates the gap, offset along the paddle normal and tangential distance. Joint changes estimate normal speed. No true contact time, ball state or touch label enters that calculation. The reference control uses the requested joint positions delayed by two ticks. It also supplies the fallback for incomplete encoder windows. Across all 24 attempts per shot, complete windows covered 444/480 rapid and 973/1,032 drill attempts.

The table measures pairwise agreement with the teacher when **both attempts touched and failed**. Each approach contributes its own agreement fraction, then the fractions are averaged. The first-six comparison had 150 pairs on 19 rapid approaches and 369 on 41 drill approaches. Pair counts do not give independent sample sizes.

| Grader | First six rapid | First six drill | All 24 rapid | All 24 drill |
|---|---:|---:|---:|---:|
| Measured joints | 79.6% | 80.7% | 74.2% | 68.8% |
| Joints rounded to 4,096 bins per turn | 78.2% | 79.8% | 72.4% | 68.2% |
| Requested positions | 66.8% | 63.6% | 61.6% | 57.3% |
| Measured joints trained only on legal outcome | 60.7% | 62.5% | 55.6% | 58.5% |

Excluding incomplete windows kept first-six agreement at 79.6% and 80.5%. The command model can score prospective strokes, but choosing its top movement gave 4/20 and 2/43, behind TT2051 at 5/20 and 5/43. Nine shots in each set had at least one successful option.

## Does the feedback help find a legal movement?

[TT2323–24](../tt2323_feedback_practice/summary.json) used the same initial six movements and the same innovations as TT2314. After a failed batch only the observed grade selects two centers for the next six variations. A public award stops practice after the current batch. The first successful movement is reissued with the same commands at both ±1 mm changes of incoming height at onset. The [audit](../../scripts/experimental/tt2324_feedback_audit.py) retrains the grader, checks score predictions and reconstructs the search. No native contact or flight labels guide these new decisions. The last two rows come from TT2314 and use the same budget until first success.

| Feedback for practice | Rapid by 6 / 12 / 18 / 24 | Drill by 6 / 12 / 18 / 24 | First win survives both shifts, rapid / drill |
|---|---|---|---|
| Measured joints | 9 / 10 / 10 / 12 | 9 / 12 / 17 / 21 | 3 / 1 |
| Rounded joints | 9 / 10 / 11 / 12 | 9 / 12 / 15 / 19 | 3 / 2 |
| Requested positions | 9 / 9 / 10 / 10 | 9 / 11 / 14 / 15 | 3 / 1 |
| Joints trained only on legal outcome | 9 / 10 / 10 / 11 | 9 / 10 / 16 / 17 | 3 / 2 |
| TT2314 privileged teacher | 9 / 10 / 11 / 15 | 9 / 14 / 17 / 21 | — |
| TT2314 tied failures | 9 / 10 / 10 / 10 | 9 / 12 / 14 / 16 | — |

On deep shots measured feedback solved ten cases that command feedback missed and lost four in exchange. It met the practice criterion on the deep drill. Rapid gained only two over tied failures and trailed the teacher by three. Neither solution rate implies robust control.

## Do grades compare across different incoming shots?

[TT2325](../tt2325_recorded_body/summary.json) used the public packets from the original single-attempt logs and evaluated agreement across failed contacts on different approaches. For hybrid grading, an outgoing trajectory takes precedence and measured joints break ties among missing departures. Only the scorer of these comparisons sees the true contact indicator.

| Group | Body, all | Optical, all | Hybrid, all | Body where track missing | Command where track missing |
|---|---:|---:|---:|---:|---:|
| 12 rapid faults, 10 without tracks | 54.5% | 65.9% | 68.2% | 53.3% | 60.0% |
| 39 drill faults, 30 without tracks | 63.2% | 68.9% | 80.1% | 69.1% | 51.5% |

The body estimate was available for 12/12 and 36/39. The rapid group failed both criteria. The sets include different motions and starting conditions. Success at comparing repeated movements on a single shot does not establish a calibrated grade across situations.

## One choice and one feedback update per arrival

[TT2326](../tt2326_one_attempt/summary.json) applied the TT1951 choice model to the six fixed movements. The model starts with 14 paired examples and sees only the chosen movement's outcome on each later approach. It carries memory from the rapid set to the drill. A win gives one. A graded failure gives half its estimated quality. The nominally cold selector lacks the 14 examples and retains the movements and grader. Reordering shuffles whole launch groups within each set. These 32 orders reuse the same cases. The first-six outcomes were inspected before the comparison.

| Rule | Rapid | Drill | Total | Median reordered total |
|---|---:|---:|---:|---:|
| Graded failures | 6 | 1 | 7 | 6 |
| Zero for a failure | 6 | 6 | 12 | 9 |
| Learn only from wins | 6 | 1 | 7 | 6 |
| Frozen | 6 | 1 | 7 | 7 |
| Cold selector | 2 | 2 | 4 | 6 |
| Fixed 0.25 for failure | 6 | 1 | 7 | 6 |
| Always TT2051 | 5 | 5 | 10 | 10 |

The graded learner chose the sixth movement 43 times. It had no rapid wins and one drill win available. Zero for failure reduced its use to 15. The zero rule beat TT2051 on just 9/32 orders. No promotion. Keep the short practice result separate from online deployment. Treat a near miss as a source of information about what to adjust. Its usefulness as a substitute for reward failed this comparison.

## Reproduction

Use the project's virtual environment with PYTHONPATH=.:src, MUJOCO_GL=egl and OPENBLAS_NUM_THREADS, OMP_NUM_THREADS and LP_NUM_THREADS all set to 1. Run python -m pytest -q tests/test_tt2320_public_departures.py to check the archive. For full regeneration from clean output folders, invoke each module via python -m scripts.experimental followed by a dot and the module name. Each invocation starts a new process.

1. tt2320_public_departures 0.
2. tt2321_body_samples design, then gather SLOT for 0, 1 and 2.
3. tt2322_body_grade.
4. tt2323_feedback_practice design, then run SLOT for 0, 1 and 2.
5. tt2324_feedback_audit, tt2325_recorded_body and tt2326_one_attempt.
