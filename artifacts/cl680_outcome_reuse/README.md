# CL680 · The apparent difference between wins and misses did not replicate

[Protocol](PROTOCOL.md) · [Source selection](../../scripts/continual/outcome_reuse.py) · [Reissue](../../scripts/continual/outcome_reuse_score.py) · [Results](results.json) · [Tests](../../tests/test_practice_weight.py)

Use the same initial table policy on the first eight [CL651](../cl651_fresh_motion/README.md) carry games. All launches differ from CL678. The table arm made 14 legal returns and eight faults. A matched subset uses the last success and subsequent terminal miss of each of the seven games with at least one success. Read the average of the selected arm inverse increments plus the practiced prior. Retain the other CL678 controls. The four releases and two camera setups are reused.

| Source | Left | Right | Total |
|---|---|---|---:|
| Practice | 5 7 12 2 | 2 11 8 10 | 57 |
| Every success | 5 6 11 7 | 9 16+ 10 10 | 74+ |
| Every fault | 5 8 10 7 | 9 7 9 10 | 65 |
| Last success | 6 7 10 3 | 9 4 12 9 | 60 |
| Matched fault | 6 5 12 6 | 11 6 10 11 | 67 |
| All movements | 5 6 10 7 | 9 12+ 8 9 | 66+ |

The right camera's second release hit the six-second cap for both success and all movements. Use the observed totals. Every success beat every fault by nine overall yet lost one on the left and tied on missing detections. Matching by game and count reversed the ordering on both cameras. Reject the broad outcome claim and any blanket rule to ignore mistakes.

Success memory beat practice by 17 and pooled by eight on observed counts, passing these narrower comparisons. This repeated the ordering on the first source. The [new conditions](../cl683_held_transfer/README.md) test that narrower signal with a same-count control. The results here do not support promotion without those checks.

With the local CL603 simulation profile run `python -m scripts.continual.native_batch outcome_reuse 0 1 2 3` then `python -m scripts.continual.outcome_reuse_score`. All table commands and native and public drop replays verified. Recorded CPU 618.71 s.
