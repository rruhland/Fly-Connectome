# CL158 · Learning which movements to avoid reduced displacement

[Protocol](PROTOCOL.md) · [Learner and scoring](../../scripts/continual/paired_practice.py) · [Results](results.json) · [Actions](actions.npz)

On each CL154 practice ball, choose an alternative from public optical estimates, then try it and the existing CL151 rule from the same simulated cut. Memorize the difference in awards. Positive means the new movement rescued a fault, negative means it displaced an older win. Ties also count toward the number of attempts. At a new cue, the player issues a single stroke, falling back to CL151 when local evidence for improvement is weak. A probe is never used to update later choices. Training needs 206 attempts vs 927 to try all pairs, counting two attempts even if the reference and challenger execute identical movements.

**Stop this representation.** The difference signal helped protect wins on both known panels. The active sampler improved only one panel over uniform sampling. Even exhaustive local differences failed to beat the reference on the other. Each cell below is the mean number of legal returns on fixed arrivals across two practice orders and 24 exploration schedules per order. These are repeated decisions on the same shots. No new games.

| Practice after 103 inputs | A / 23 | A stable | B / 29 | B stable |
|---|---:|---:|---:|---:|
| CL151 | 11 | 9 | 18 | 13 |
| Paired practice | 13.52 | 10.02 | 17.35 | 13.15 |
| Uniform challenger | 13.00 | 9.77 | 17.48 | 13.15 |
| Only rescues | 12.77 | 9.40 | 15.35 | 11.85 |
| Drop displacements, keep ties | 12.88 | 9.77 | 16.44 | 12.58 |
| Drop rescues | 11 | 9 | 18 | 13 |
| Shuffle experience across inputs | 10.12 | 7.94 | 15.73 | 11.08 |
| Reset at roster change | 13.12 | 9.79 | 17.42 | 13.00 |
| Freeze at roster change | 12.19 | 9.19 | 18.02 | 13.04 |
| All combinations | 13 | 9 | 18 | 15 |

With paired practice the mean results after 0, 8, 24, 48 and 103 balls were 11 → 11.67 → 11.54 → 12.33 → 13.52 on A and 18 → 18.10 → 18.38 → 18.23 → 17.35 on B. First five probes changed from 2 to 3.10 and 4 to 3.75. After the roster change, A gained 2.00 and lost .67 relative to the boundary. B gained .98 and displaced 1.65. Both orders finished below 18 on B. A single update never changed the next practice ball's legal result. Each schedule tested 102 such writes.

Dropping negative differences but keeping ties cost .64 and .91 returns vs using all signs. Relative to CL151 the mean displacement rose from .52 and 1.67 to 1.42 and 2.81. This isolates the value of credit for a failed challenger on a **paired practice reset**. The no-rescue ablation necessarily falls back because it has no positive evidence. A successful reference and failed challenger are both needed to construct a negative difference. These data cannot establish that lone errors in live games improve future play.

Actions in the archive are indexed by schedule, role in results order, probe checkpoint (steps followed by the practice boundary) and held-out input. Challenger and next-write arrays are indexed by schedule then active or uniform. Next-write rows represent negative, tie and positive differences with count, changed policies, gained and lost returns. Orders use the original CL154 sequence then exchange the two contiguous groups. CPU cost .61 seconds using cached trials. Controls named no_gain and no_loss drop only the specified difference sign, additional to the registered single-sign controls. The shuffled-key comparison moves each paired record together. A different permutation is applied to each prefix length using the same seed.

```sh
export PYTHONPATH=.:src OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.continual.paired_practice
.venv/bin/python -m pytest -q tests/test_paired_practice.py
```
