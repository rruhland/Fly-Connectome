# CL397 · Even labeling the context did not fix cross-condition learning

[Protocol](PROTOCOL.md) · [Addressing](../../scripts/continual/effect_recall.py) · [Results](results.json)

The 43 historical CL391 offers use a different motor, changed partners between axes and combined gains and mixing. Ordinary intervals and the two change directions alternate every two offers. The 21 changed revisits follow at least one intervening other setting. Actual gains still drift on each revisit. Pairwise attention reads from all earlier six-command histories according to the odds of a common disturbance to the five motors. No dedicated sensing.

| Information | Changed revisit A, n=12 | Changed revisit B, n=9 | All 43 |
|---|---:|---:|---:|
| No correction | 10/5 | 4/3 | 29/21 |
| Current movement | 7/5 | 5/4 | 25/20 |
| One persistent distribution | 5/4 | 6/3 | 25/20 |
| Evidence addressing | 7/3 | 5/4 | 26/18 |
| Uniform | 7/5 | 5/5 | 26/21 |
| Strongest | 8/3 | 5/2 | 27/17 |
| Privileged separate stores | 6/5 | 6/2 | 26/20 |
| Exact map after six | 11/8 | 6/4 | 37/30 |

Legal / stable under both ±1 mm shifts. **Stop.** Privileged context labels tied current evidence on pooled changed revisits. The exact mapping after six still offered 12 extra legal returns over current evidence across the full panel. The sparse single-source hypothesis cannot represent an arbitrary gain change and off-axis term together as a single candidate, and natural prefixes constrain only some command combinations. The results leave their relative roles unresolved. Simply retrieving a past correction more reliably has little support here.

Run `python -m scripts.continual.native_batch effect_recall_trials 0 1`, then `python -m scripts.continual.effect_recall_score`. Checked nominal sequences and uncorrected awards against CL391, common prefix in all native branches, replay of all estimates and commands. 819 branches, 30.80 CPU seconds, 28.37 s elapsed. Full addressed update and remaining commands median 2.83 ms, p99 9.35 ms, maximum 9.54 ms.
