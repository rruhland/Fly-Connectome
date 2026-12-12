# How often does a difficult approach recur?

Among 44 unusual missed returns, **13** had no earlier example within the [TT988](../tt988_public_support/README.md) camera radius. Nine others had only nearby failures. A learner that could turn every earlier failure into a successful demonstration would raise the number of misses with five nearby successes from **9 to 12** on these recorded trajectories.

| Prior examples within radius 1.252 | TT969 of 23 unusual misses | TT994 of 21 unusual misses |
|---|---:|---:|
| At least one prior win | 11 | 11 |
| Earlier faults only | 7 | 2 |
| No earlier example | 5 | 8 |
| At least five prior wins | 4 | 5 |
| At least five prior examples of either outcome | 5 | 7 |

The archive starts with TT905, then adds TT957, TT969 prior and TT994 prior in order. Each target excludes its own launch and every later arrival. This diagnostic includes familiar and unusual earlier examples. It omits other historical courses and teacher demonstrations. The player did not carry all these movements.

The radius is the 95th percentile of distance to the fifth nearest TT905 first-half observation, measured on the second half. The same radius stratifies [TT1130](../tt1130_crossed_swings/README.md) transfers. Of the 520 tested pairs, the borrowed drive from the target's own arm state earned 86/118 inside this radius and 95/402 outside. With the exact donated arm state it earned 67/118 inside and 71/402 outside. Pairs share targets, differ in original difficulty and were selected among the four nearest earlier unusual wins. Even within this radius, successful transfer is far from guaranteed.

The counts depend on the scale. At half the radius 36/44 misses had no earlier example. At 1.5 times the radius six did. The [practice variation screen](../tt1132_practice_axes/README.md) tests which synthetic changes might increase coverage. None of these counts predicts a live score.

[Results and input digests](summary.json) · [Source](../../scripts/experimental/tt1131_practice_recurrence.py) · [Tests](../../tests/test_tt1130_crossed_swings.py)

Run `.venv/bin/python -m scripts.experimental.tt1131_practice_recurrence` with the same environment as TT1130.
