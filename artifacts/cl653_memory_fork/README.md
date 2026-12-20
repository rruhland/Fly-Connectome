# CL653 · The first revised miss changed later actions

[Protocol](PROTOCOL.md) · [Reissue](../../scripts/continual/memory_fork.py) · [Evidence](results.json) · [Tests](../../tests/test_moving_forecast.py) · [Active intervention](../cl654_exchange_play/README.md)

Reissue [CL651](../cl651_fresh_motion/README.md) in order. Compare twice with carry, both continually updating. Number starts from one. The first different command occurred at tick 338 on start 8, two ticks into the last approach. Both failed after three returns. Both had the same arm memory before that game. No previous action differed. At each subsequent start exchange the arm statistics temporarily and check whether each recipient reproduces the donor's actions from the donor's public observations. Stop at the first differing command. Restore the original memory for the next independent intervention.

| Start | Original scores, twice / carry | First different command | Twice with carry arm | Carry with twice arm |
|---|---|---:|---|---|
| 8 | 3 / 3 | 338 | 338 matched | 338 matched |
| 9 | 1 / 1 | 48 | All 222 | All 228 |
| 10 | 2 / 2 | 62 | All 335 | All 329 |
| 11 | 2 / 4 | 54 | First 454 | All 310 |

On starts 9–11 the initial movement already differed on its first command. Equal scores concealed different trajectories. On start 11, carry with twice memory reproduced the complete two-return game. The reverse matched through the fourth score, then diverged two ticks into the fifth approach. The full two-way criterion failed. No extrapolation after the divergent command. CL654 plays out both interventions.

Run `python -m scripts.continual.memory_fork`. Primary public reissue and analysis, 2.86 CPU seconds.
