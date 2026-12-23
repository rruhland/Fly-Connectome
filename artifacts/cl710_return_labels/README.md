# CL710 · Keeping the drop updates cost three returns

[Protocol](PROTOCOL.md) · [Actor and acquisition](../../scripts/continual/return_labels.py) · [Score](../../scripts/continual/return_labels_score.py) · [State](state.json.gz) · [Evidence](results.json)

After eight CL651 games and [CL709](../cl709_native_labels/README.md) slot zero, reconstruct 37,800 overlapping joint targets from that exact drop. Transfer only motor statistics. The shifted and confidence arms share the full arm's features, duration, commands and observed trajectory. Reload from disk before switching back to table play. All arms continue to learn in eight complete CL624 development starts with separate launch IDs.

| What survived the switch | Returns per start | Total | Median |
|---|---|---:|---:|
| Table memory alone | 2 1 3 1 1 2 2 4 | 16 | 2 |
| Full joint memory | 2 1 2 1 1 2 2 2 | 13 | 2 |
| Shifted new labels | 2 1 1 2 1 1 3 5 | 16 | 1.5 |
| Confidence only | 3 2 3 3 1 4 2 2 | 20 | 2.5 |

Full preserved median and immediate successes, just clearing the 80% retention floor. It lost two games and improved none vs ignoring the drop. **Stop unrestricted transfer.** The [CL693](../cl693_conditional_return/README.md) gain did not repeat here. Confidence alone kept the starting readout unchanged while changing how much new evidence can move it. Its higher total is exploratory.

All 65 legal shots got replies. Full saw eight multi-dimensional changes and one repeated change. No immediate failures. Native replay verified event and placement digests and public commands. The extra recount requires a prior arm contact on each scoring landing and checks every point's opening and closing count against delivered shots. The initial feed's legal landing earns zero. All games ended in arm failure. The development roster, assisted forecast, direction logic, ready recovery and pooled table initialization preclude a qualification claim. Full controller p99 2.27 ms, three calls over 16.67 ms. Full loop p99 58.84 ms under load. CPU 365.17 s.

Use the CL709 environment. For regeneration in a disposable copy run the following commands in order.

```sh
python -m scripts.continual.return_labels -1
python -m scripts.continual.native_batch return_labels 0 1 2 3
python -m scripts.continual.native_batch return_labels 4 5 6 7
python -m scripts.continual.return_labels_score
```
