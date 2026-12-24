# CL951 · Fixing the two-rate table input changed the prior and preserved the timing decision

[Protocol](PROTOCOL.md) · [Input helper and trials](../../scripts/continual/table_receipts.py) · [Motor](../../scripts/continual/table_receipts.cjs) · [Audit](../../scripts/continual/receipt_audit.py) · [Clock evidence](audit.json) · [Game results](results.json)

CL819 records eight first-slot changes followed by eight second-slot changes. The two current commands are columns **0 and 8**. CL864 and CL886 took 0 and 1, combining the current first-slot command with the preceding interval's first-slot command. This affects studies inheriting those training priors, including CL904. CL819's full two-block representation is intact. Historical files and recorded performance are preserved. Use `table_receipts.current(point)` for new paired receipts. It checks the sum against the difference in recorded joint references.

Across 25 points from 24 CL651 games, 1,784 of 4,187 intervals differed, including most of the 1,844 with movement detected by either sum. Adjacent temporal correlation fell from .760 to .648. The maximum absolute change in a mean response coefficient was .053 for the varied body prior and .090 for the narrow one. See [CL952](../cl952_body_recheck/README.md) for that separate comparison.

| CL904 timing rerun | Active strikes | Pairs / fourth | Near 16 cm | Reversals/s | Jerk/speed |
|---|---:|---:|---:|---:|---:|
| Original player | 23 | 5 / 4 | 3 | 15.17 | 752 |
| Historical table timing | 17 | 4 / 3 | 0 | 14.83 | 684 |
| Corrected table timing | 18 | 4 / 3 | 0 | 14.63 | 687 |
| Corrected adjacent only | 18 | 4 / 3 | 0 | 15.46 | 711 |

The corrected timing still failed both retention of strike counts and the reversal target. Both new players changed all ten activated releases, missed the same two and made no play writes on four holds. Same programmed calibration, assisted drop, passive first contact and two-second censoring. This tests timing alone on reused CL902 examples. All 601 corrected readouts passed a separate dense solve. Keep the original player. CPU 151.08 s for the final game comparison plus 0.58 for the audit, excluding Node.

```sh
python -m scripts.continual.table_receipts prior
python -m scripts.continual.receipt_audit
python -m scripts.continual.native_batch table_receipts 0 1 2 3
python -m scripts.continual.table_receipts score
```
