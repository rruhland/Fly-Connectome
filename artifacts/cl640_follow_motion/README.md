# CL640 · Keep learning the motion past the forecast

[Protocol](PROTOCOL.md) · [Policy](../../scripts/continual/follow_motion.py) · [Scorer](../../scripts/continual/follow_motion_score.py) · [Update tests](../../tests/test_follow_motion.py) · [Results](results.json)

The earlier arm stopped commanding motion two ticks beyond the forecast. On [CL639](../cl639_effect_spacing/README.md) the ball separated later than that in 24 of 25 displaced wins for the short diagnostic teacher. Keep both frozen policies identical until the forecast boundary. From then on, read the rest of the demonstrated arm effects. Use four-tick intervals and the same direct feedback through the 46-tick window. For truncated observations, hold the last observed reference and clear dynamic features. All learned effects here are from CL636. No same-shot teacher labels. This is assisted imitation from a single forecast and prior direction choice.

| Condition | Legal of 93 | Stable | Saves vs rolling | Lost vs rolling |
|---|---:|---:|---:|---:|
| Rolling with optical revision | 69 | 64 | 0 | 0 |
| Single then continue | 55 | 44 | 2 | 16 |
| Short then continue | 60 | 52 | 1 | 10 |
| Short plus updates | 60 | 50 | 2 | 11 |
| Misassign joint labels | 31 | 25 | 0 | 38 |

Continuing the single readout gained 19 and displaced three compared with CL637. Continuing the short readout gained **20 and displaced three** compared with CL639. That is a substantial gain over the truncated controller. It leaves a gap of nine to rolling. This test changes both the movement after forecast and its duration. It cannot distinguish their contributions.

At each tick, every earlier issued command gains a label for the newly observed duration. Add that experience to the arm map with the initial prior scaled down to one average branch. Compare with rotating the action labels between joints. The first command difference from rotating labels was at index two on every decision. Updating and frozen both scored 38 then 22 across halves. Wrong credit hurts and correct credit did not beat frozen. The active-play threshold was met. See [CL641](../cl641_follow_games/README.md).

Reconstructed 20,105 nominal commands, verified both unchanged prefixes, and checked independent replay including shifted trials. Corrected an interval boundary in the update code before collecting records and restarted all workers. Run `python -m scripts.continual.native_batch follow_motion 0 1 2 3` then `python -m scripts.continual.follow_motion_score`. Primary implementation and verification. Recorded CPU 67.32 s.
