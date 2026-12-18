# CL501 · Rate clipping flags eight losses but restoring motion saves none

[Plan](PROTOCOL.md) · [Actions](../../scripts/continual/rate_overflow.py) · [Audit](../../scripts/continual/rate_overflow_score.py) · [Evidence](results.json) · [Tests](../../tests/test_fall_memory.py)

On 86 longer approaches in CL486 development, the public signed mixture lost more than .2 summed rate units on pan or 1 on wrist flex on eight of 23 losses and zero of 63 wins. Four came exactly at three returns. This exploratory association was found by table_failure_map. It suggested restoring the lost integral by moving each joint earlier or later within the same movement. Test in two histories of [CL467](../cl467_revisable/README.md) that overlap development. Verify the clipped version reproduces every original command. Change five offers per history, leave the last four cycles before expected arrival intact. Score legality and retention under ±1 mm incoming shifts.

| Legal / stable | A, 77 | B, 84 |
|---|---:|---:|
| Original | 53 / 49 | 60 / 56 |
| Proportional to spare capacity | 53 / 49 | 60 / 56 |
| Nearest cycle | 53 / 49 | 60 / 56 |
| Reverse | 55 / 50 | 60 / 56 |

Both restorations failed. Reverse saved 4761 leg 3 stably and 11008 leg 3 nominally in A and saved none in B. No displaced wins. The association may reflect difficulty of the shot or extrapolation beyond demonstrated movements. It does not establish that losing the requested displacement caused the losses. [CL502](../cl502_encoder_brake/README.md) tests actual speed.

Use CL467 settings and run `python -m scripts.continual.native_batch rate_overflow 0 1 2 3` then `python -m scripts.continual.rate_overflow_score`. Independent diagnosis and suggestion by table_failure_map, implementation and scoring by primary. 421 native branches, 73.10 worker CPU seconds and 39.87 seconds elapsed.
