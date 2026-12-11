# Which part of the teacher movement mattered?

**Ten early controls rescued five of nine hard misses with a live TT553 finish. Only one of the five following offers paid.** These are the nine selected TT627 failures on which TT626 found no small direction that worked at all three strengths.

| First ten commands | Next ten commands | Legal | Answered | Following legal |
|---|---|---:|---:|---:|
| TT553 | TT553 | 0 | 0 | 0 |
| TT553 | Delayed teacher | 3 | 3 | 3 |
| TT553 | Whole teacher finish | 4 | 4 | 2 |
| Early teacher | TT553 | 5 | 5 | 1 |
| Early teacher | Delayed teacher finish | 2 | 2 | 1 |
| Early teacher | Whole teacher finish | 7 | 7 | 5 |

Each column of the crossover uses the same commanded motor rates from TT627 or the same feedback law. A different initial movement can leave the arm at a different joint position and tracking reference. All branches restore TT553 on observed departure or after twenty controls. One splice ended its override a tick early at visible departure. On the four arrivals needing the whole teacher rather than delayed guidance, the early prefix with a live student rescued 4126 and 10857. Neither half by itself rescued 9487 or 15222. Combining the whole finish with the student prefix even rescued 9584 where the whole teacher failed.

The next question is whether changing preparation improves several direct finishes on the same shot. The teacher tape is available only in retrospective training. Eleven new legal outcomes passed independent signed replay and geometry checks. The branches took 69 CPU seconds including shared prefixes, with another 84 for verification.

[Protocol](protocol.json) · [Per-shot results](summary.json) · [Replay](signed.json)

```bash
for i in 0 1 2; do python -m scripts.experimental.tt633_crossover "$i" & done
wait
python -m scripts.experimental.tt633_report
```
