# CL438 · Better prediction did not reliably improve control

[Plan](PROTOCOL.md) · [Simulator](../../scripts/continual/response_drop.py) · [Scoring](../../scripts/continual/response_drop_score.py)

All arms use the same CL435 table motor, updating throughout each drop. Only feedback between reads changes. Entries give consecutive flights / maximum 50 ms speed in degrees per second. Stars denote active at three seconds. All native reissues and clearances passed. Initial qualified rises on the changed releases were 12.88–12.99 cm regular and 12.64 cm irregular for every variant.

| Missing feedback | Regular center | Regular changed left | Irregular center | Irregular changed left |
|---|---:|---:|---:|---:|
| CL435 held reading | 9* / 18.4 | 8* / 56.9 | 9* / 39.3 | 4 / 67.5 |
| Whole mixture | 8* / 18.5 | 8* / 66.1 | 2* / 33.1 | 5 / 71.3 |
| Fresh response | 9* / 16.0 | 3 / 60.7 | 9* / 24.5 | 2 / 23.8 |
| Table response | 8* / 15.9 | 5* / 42.3 | 9* / 40.4 | 6 / 70.2 |

**Stop.** One extra changed flight from mixing came with a higher peak and a large loss in the other irregular case. Fresh response gave lower centered peaks, then lost on both changed cases. The CL437 prediction screen alone would have selected a worse controller. Do not use simulated target rates as real speed limits.

With CL432 settings run `python -m scripts.continual.native_batch response_drop 0 1 2 3`, then `python -m scripts.continual.response_drop_score`. Primary, 212.49 CPU seconds.
