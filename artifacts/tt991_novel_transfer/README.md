# Can nine coaching repairs transfer to other mixed shots?

[Design](protocol.json) · [Summary](summary.json) · [Code](../../scripts/experimental/tt991_novel_transfer.py)

Use each of the nine TT990 repairs on all 53 TT969 prior approaches that exceeded the TT988 cutoff at +6. No launch ID is shared. The reference rehearsal matched 52 of 53 awards. Test the teacher's own feedback drive, its change from the original drive on the teaching shot and that change resampled by projected time difference. The two additive methods depend on a logged target drive and are training diagnostics.

| Reuse | Misses fixable by any of nine, out of 23 | Nearest optical gains / losses | Change only if closer than all earlier wins |
|---|---:|---:|---:|
| Whole movement | 1 | 1 / 18 | 0 / 3 |
| Difference | 8 | 5 / 17 | 2 / 4 |
| Difference with time shift | 9 | 4 / 18 | 1 / 3 |

Only nine decisions changed under the proximity restriction. Even the best hindsight coverage was below the ten required for another decision study. Do not tune the distance. Compare a different action space. Cost 157 CPU seconds. Use `python -m scripts.experimental.tt991_novel_transfer run 0` with slots 0 through 2 then `report`.
