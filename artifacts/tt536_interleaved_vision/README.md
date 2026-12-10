# TT536 · Real odd-clock stereo for the direct arm

**A genuine extra photo between original exposures improves immediate vision and rescues a real return on the fixed direct arm.** The eight-point paired pilot goes 9→23 legal, all powered, median .5→3, with three improvements and no regressions. The lateral missed opening on 9899 becomes a legal answered opening and eventually six returns. This is a balanced pilot on preexisting actual physical starts, not an independent full-streak benchmark. Compute cost rises from 12.80 to 21.54 ms per complete physical control on this worker, above the 16.67 ms real-time budget.

## What changed

At 60 Hz the retained TT503 originally receives real even-clock stereo at 30 Hz, with the even tracker propagating to odd clocks. TT42 added denser images to a private planner/twin only, explicitly leaving the direct input path alone. TT536 installs a **second independent, same-resolution stereo estimator with the original learned 30-Hz checkpoint**. The second track samples real odd camera exposures at its own actual timestamps, so neither estimator's image interval is halved. Every original even-clock observation still comes from the unchanged original even track. On an odd clock the direct actor receives the accepted estimate only if it is synchronized to that genuinely observed odd tick, and it falls back to the exact original propagation when unsupported or grossly inconsistent. There is no simulator truth, referee trigger, private planner, weight change or lookahead in the direct actuator or optical estimator.

The error diagnostic follows eight existing signed full point tapes with actual independent camera exposures and a separate native evaluator truth vector after each public computation. All eight native outcomes, actions and placement traces reproduced exactly, and all five with archived even raw RGB and full public history matched bitwise despite additional rendering. A separate disabled actual native role reproduces its original actions, events, placements, raw camera hash and public observations with no odd exposure. Pilot assignments are eight other older archived trajectories, two paid and two missed in each width, sealed before the optical experiment.

## What the cameras now know at decision time

Euclidean errors are calculated on common actual measured near inbound states (native y from −1.64 to −.50 m, incoming vy below −1.10 m/s), not selected according to which optical estimate looked good.

| Same native camera clock | Common packets | Stock position MAE | Interleaved | Stock velocity MAE | Interleaved |
| --- | ---: | ---: | ---: | ---: | ---: |
| Actual inbound odd | 165 | 3.77 mm | 1.44 mm | .316 m/s | .073 m/s |
| Odd immediately after true near bounce (≤25 ms) | 12 | 30.27 mm | 1.22 mm | 3.550 m/s | .275 m/s |
| Actual inbound even | 164 | 1.27 mm | 1.27 mm | .078 m/s | .078 m/s |

Both methods supplied a valid input at all 165 tested odd approaches. The new mode used 163 genuine newly exposed estimates. Position P90 on these odd clocks goes 3.94→2.69 mm and velocity errors over .5 m/s go 12→4. Equal-weighting the eight release means still gives 3.03→1.49 mm and .241→.082 m/s, with improvement in both widths and in the smaller early-fault group. Of 165 fixed-tape odd approaching decisions, 118 materially change the proposed control. On 25 even controls the current optical packet still matches exactly, but the actor's **prior changed odd history** changes its proposed action. This is an expected temporal coupling and does not mean even-camera parity failed.

The strongest optical effect is avoiding stale pre-bounce propagation while the independently timed odd exposure already **sees** the real bounce. Better state estimates alone cannot guarantee a match to the frozen motor field. That is why the separate native points determine whether the change is useful.

On the post-bounce clock closest to the median original position error, the native ball rose at 2.19 m/s. Stock estimated a descent of 2.77 m/s. The extra exposure estimated a rise of 2.11 m/s. This comparison reuses identical arm commands on serve 7047. [View the bounce at both camera rates](bounce-camera-timing.png)

## Native direct pilot

| Old assigned start | Width | Stock → interleaved legal returns |
| --- | --- | ---: |
| 15747 | compact | 0→0 |
| 14735 | compact | 0→0 |
| 7754 | compact | 1→6 |
| 4345 | compact | 5→5 |
| 9899 | lateral | 0→6 |
| 12751 | lateral | 0→0 |
| 4937 | lateral | 1→1 |
| 9449 | lateral | 2→5 |

All eight first physical arrivals and all gameplay through the first different control matched. Every opening was physically touched in both roles. All four originally paid openings stay paid. 9899 is the only strict same-arrival opening repair, and gets a real far answer. The next stock/dense receipt on already-paid 7754 also changes fault→legal, but its physical incoming need not stay identical after the earlier altered departure. No absent feeds or incomplete point outcomes occur in this pilot.

On exact 9899, the attained contact-to-racket-center distance falls from 61.0 to 49.7 mm, with the contact clock moving about 2.08 ms later. The actual contact locations are approximately (−.086, −1.551, 1.058)→(−.087, −1.559, 1.057) m. Both complete point traces independently replay from signed commands without running the pupil, with exact events, placements and 6,291 clearance samples, zero penetrations. This center-distance change is specific to that shot. Total contacts rise 17→31 because the policies induce different longer rallies, not because the extra camera generally makes missed contacts hit. The first-impact positions and all subsequent actual shot offsets are included separately in the physical audit.

| Full control-loop budget | Stock | Interleaved |
| --- | ---: | ---: |
| Number of controls | 1,781 | 3,222 |
| Mean CPU / control | 12.80 ms | 21.54 ms |
| Mean wall / control | 13.23 ms | 21.57 ms |
| Mean sensor CPU / control | 8.32 ms | 16.63 ms |
| Total CPU, all 8 points | 22.79 s | 69.39 s |
| Actual physical simulation | 29.64 s | 53.63 s |

Longer points compound the per-clock rendering cost. The software-native benchmark still advances physical simulation in exact prescribed control steps. It does not imply this implementation runs at 60 Hz wall time. Retest the unchanged dense policy on genuinely fresh complete streaks before promoting it, and evaluate cheaper exposure scheduling separately on old optical data before giving it new games.

[Timing and optical metrics](optical-report.json) · [Complete native pilot](native-report.json) · [Actual contacts and full-clock processing](impact-and-cost.json) · [Signed rescue](signed-rescue.json)

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt536_interleaved_vision audit --core 4
python -m scripts.experimental.tt536_interleaved_vision live --core 4
python -m scripts.experimental.tt536_phase_audit
python -m scripts.experimental.tt536_rescue_witness --core 4
python -m pytest -q tests/test_tt536_interleaved_vision.py
```
