# A simpler lookup by rank beat sharing credit across similar movements

The 72 [TT1473](../tt1473_unified_wings/README.md) approaches include 48 original misses. Choose from the ordinary stroke, the weighted mean of twelve earlier successful movements and eight nearby movements each from earlier wins and misses. Each example uses only its current public camera, reference and body history. Fit by kernel ridge regression on binary practice awards, excluding every matching launch and release. This is a historical evaluation with overlapping training folds.

| Choice | Legal | Left | Right | Saved | Lost |
|---|---:|---:|---:|---:|---:|
| Incumbent | 24 | 11 | 13 | 0 | 0 |
| Share by motion and observation | 26 | 13 | 13 | 5 | 3 |
| Share by rank and observation | 28 | 15 | 13 | 8 | 4 |
| Shuffle credit within each practice case | 13 | 8 | 5 | 0 | 11 |
| Exclude earlier failed donor paths | 24 | 12 | 12 | 4 | 4 |
| Always use the mean | 25 | 16 | 9 | 10 | 9 |
| Any winning option, with hindsight | 49 | 28 | 21 | 25 | 0 |

The richer value model gained two, below four required, and trailed rank. The rank rule treats each retrieval position as a separate action. All eight of its gains came from using the mean. The [separate live test](../tt1477_left_average/README.md) failed to reproduce the apparent left advantage. Stop these substitutions.

The first preflight stopped before fitting because the archive check sliced ten columns for an eleven-component key. The [final protocol](protocol.json) changes only that script hash from [preflight](preflight.json). Tests compare the deleted-block prediction with a direct refit.

[Results](summary.json) · [Runner](../../scripts/experimental/tt1475_context_value.py) · [Tests](../../tests/test_tt1473_unified_wings.py)
