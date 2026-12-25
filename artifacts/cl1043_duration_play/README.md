# CL1043 · Better timing survived movement, three pairs did not

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/duration_play.cjs) · [Learning](../../scripts/continual/duration_play.py) · [Audit](../../scripts/continual/duration_play_score.py) · [Results](results.json)

**Reject both time corrections for joint control.** On 32 common later third contacts the transferred slope cut provisional timing error from 32.28 to 18.89 ms and first confirmation error from 23.85 to 12.44 ms. Relearning from zero reached 21.02 and 14.75 ms. Both lost the same three lower flexible pairs as CL1041. The training slope came from another set of simulated bounce sessions. Only that slope was frozen in the transfer arm. All versions adapted motion and steering.

| Simulated controller | First four drops, pairs / fourths / hits | 44 later, pairs / fourths / hits | Low flexible pairs | Rigid higher pairs / fourths / hits |
|---|---:|---:|---:|---:|
| Transferred | 3 / 3 / 17 | 25 / 21 / 103 | 2 of 9 | 8 / 8 / 39 |
| Relearn from zero | 3 / 3 / 16 | 24 / 17 / 101 | 2 of 9 | 7 / 6 / 35 |
| Original | 3 / 3 / 16 | 28 / 20 / 108 | 5 of 9 | 7 / 5 / 31 |

Transferred gained pair 102919, lost 102905, 102928, 102930 and 102937. Gained through fourth on 102902, 102915, 102919 and 102944, lost 102924, 102936 and 102946. Eight missed starts each. No early or held activations. Five preparation flags for each change vs four original. Over 50.23 matched seconds measured rapid turns/s fell to 2.51 from 2.75, all turns/s to 15.69 from 15.87. Jerk/speed rose to 746 from 706. Median longest active run two throughout.

Both learning histories were replayed independently with a second check of every correction and dense pitch solve. Changed the archive role name from frozen to transfer to distinguish the fixed timing lesson from an older frozen body comparison. Only metadata changed. Restored camera scalar types on JSON replay after a last-bit difference in summation. Recomputed scales and issued commands now match exactly.

Run `python -m scripts.continual.native_batch duration_play 0 1 2 3` then `python -m scripts.continual.duration_play_score`. Successful generation and verification 487.57 Python CPU seconds excluding Node, an initial method-name conflict and audit retries.
