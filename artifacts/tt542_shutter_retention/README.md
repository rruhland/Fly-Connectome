# TT542 · Retention after adding the frozen shutter

The camera-only shutter **lost three real previously paid openings** on the 24 earlier TT489 starts, all lateral. The original TT503 retained every one of these exact first playable replies. TT542 replayed one frozen variant, the unchanged TT537 shutter and TT503 motor field, on every original signed assignment and ordinary win-carry continuation, with the unchanged TT478 physical opponent.

This is a retrospective retention cohort, **not** a new random sample. All 24 previous stock results are the original archived native control, not a differently enrolled replay. A separate disabled reference run reproduced all 295 original issued controls, native events, placements and award stamps on 3719 with no odd image. That original archive has no saved raw pixels. No scored retention outcome tuned the shutter.

| Complete untruncated streaks | Original | Shutter |
| --- | ---: | ---: |
| Formerly paid first real receives still paid | 24 | 21 |
| Median | 4 | 2.5 |
| Total legal | 118 | 101 |
| Powered | 117 | 100 |
| Zero-return streaks | 0 | 3 |
| Compact median | 2.5 | 4.5 |
| Lateral median | 4 | 2 |

Eight streaks improved, thirteen shortened and three tied. The large 4079 gain, 2→21, coexists with the definite lost openings. The old and shutter role each had three true no-feed points, which carried no return count and were not called arm faults. The first **playable** opening in every assigned stream had the same incoming physics and exact prestrike commands across roles. The failed retention cases are 9908, 8535 and 4416. Each previously scored the identical first incoming and produced a four-return streak. Each new arm still physically touched it and faulted onto its own half. No ordinary winning stroke was denied because the rival missed its answer (one such legal winner per role).

## Where the first lost opening changes

The earliest strict paid loss in the sealed order was **9908**. Both actual point traces were reissued independently with exact signed actions, physical events, placements and reconstructed public observations, and 5,536 CAD checks with no penetration. On the archived stock and new shutter roles, the two trajectories share the actual ball, encoder and reference state until **control 67**, an odd control at about 1.12 s when the ball is still visibly approaching from y≈+.33 m. The first motor changes when the newly exposed estimate replaces ordinary propagation. At that exact common state the new position/velocity estimates are **worse**, not better: position error 1.07→4.31 mm, velocity error .019→.077 m/s. At other early clocks the direction reverses. For example at odd 73 the new position error is 1.12 mm versus 7.66 mm for the old propagation on the same attained trajectory. One adverse sample does not contradict TT536's aggregate post-bounce improvement.

The actual hit arrives 4.17 ms later under shutter, and actual contact-to-racket-center distance widens **47.2→55.6 mm**. Native forward/upward separation changes **3.69/5.20→1.88/4.48 m/s**. The new ball physically lands on the near half. The first shifted action is identified causally by the paired prefix, but the later geometry and outgoing direction arise under a sequence of different feedback decisions. This trace does not identify one joint, one late clock, or a single learned history feature as sufficient cause.

**Do not substitute shutter for the original paid skill base on this evidence.** The independently enrolled TT537 median gain is real as measured, and the 24 previously paid retention failures are also real. An alternative has to preserve useful prior movements while using newly available observations. This test does not refit the motor, alter the sensor trigger, or qualify one mechanism on the basis of the visible gain. On this retention hardware the shutter used 17.81 ms mean process CPU per physical control, with 67.79% over 16.67 ms. The archival comparator has no corresponding per-control timing, so this is not an exact timed speed comparison.

[All original and reused complete scores](results.json) · [Disabled native parity](disabled-parity.json) · [Matched loss optical and physical evidence](paid-loss-native-trace.json)

## Reproduce

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
python -m scripts.experimental.tt542_shutter_retention sentinel --core 4
python -m scripts.experimental.tt542_shutter_retention play --core 0 --part 0 --parts 2
python -m scripts.experimental.tt542_shutter_retention play --core 4 --part 1 --parts 2
python -m scripts.experimental.tt542_retention_report
python -m scripts.experimental.tt542_loss_witness --core 0
python -m pytest -q tests/test_tt542_shutter_retention.py
```
