# Does a borrowed swing need the arm that prepared it?

Across 44 failed approaches, four earlier successful swings could rescue **nine** with the current arm state. Supplying the exact state of the arm that demonstrated each swing raised this to **15**. Even with hindsight, only 16 failures had a legal alternative across all 12 combinations. Neither roster met the planned threshold of reaching half its failures with the matched arm and swing. Leave the player unchanged.

| Intervention six controls after onset | TT969 misses recoverable of 23 | TT994 misses recoverable of 21 | Nearest example saves of 44 | Nearest example spoils of 86 wins |
|---|---:|---:|---:|---:|
| Borrow the drive | 5 | 4 | 5 | 33 |
| Borrow the arm state and keep the current drive | 7 | 4 | 10 | 27 |
| Borrow both from the same example | 6 | 9 | 9 | 41 |
| Any of the above in hindsight | 7 | 9 | — | — |

Use all unusual +6 approaches from the [TT969](../tt969_mixed_offset/README.md) and [TT994](../tt994_mixed_reflex/README.md) prior players. Rank earlier successful unusual approaches by [TT988](../tt988_public_support/README.md) camera distance. TT969 gets the 28 TT957 successes. TT994 also gets the 30 TT969 successes. Exclude any shared launch. The first two result columns allow a different choice among the four nearest demonstrations for each arrival. The last two columns always select the nearest example.

The [TT1105 training referee](../tt1105_replay_physics/README.md) reproduced all 175 original awards including the TT957 sources. It scored 1,560 additional combinations. Each exchange preserves the incoming ball, table contact, opponent and time. It can replace the six learner joint positions, velocities, control references and solver warm start plus the previous encoder reading. Each drive is reconstructed from the recorded signed controls and encoder feedback. The feedback responds to the new posture. The underlying drive remains fixed through the historical continuation. This omits subsequent camera-dependent changes. Trials use the historical mount with the [known jaw interference](../tt1063_bounce_replay/README.md).

All 16 recoveries came from the 35 original faults with a measured paddle separation. None of nine faults without a separation was rescued. Thirteen of 44 had no earlier camera neighbor in the [broader archive check](../tt1131_practice_recurrence/README.md). An exact body swap is unavailable during play. No new policy, game or streak was tested. The findings concern only these donors, cut time, clock and drives. Earlier alignment or other demonstrations could change the coverage.

[Protocol](protocol.json) · [Trial matrix](trials.json.gz) · [Summary](summary.json) · [Source](../../scripts/experimental/tt1130_crossed_swings.py) · [Tests](../../tests/test_tt1130_crossed_swings.py)

From the repository root use `PYTHONPATH=.:src`, `MUJOCO_GL=egl` and one BLAS, OpenMP and LP thread. Run `.venv/bin/python -m scripts.experimental.tt1130_crossed_swings run --core 2` with an available core. This replay took 26.54 process CPU seconds excluding subprocesses.
