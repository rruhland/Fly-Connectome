# CL451 · Success history does not beat simple geometry reliably

[Plan](PROTOCOL.md) · [Mechanism](../../scripts/continual/contact_support.py) · [Trials](../../scripts/continual/contact_support_trials.py) · [Audit](../../scripts/continual/transfer_audit.py)

Use 221 successful and 144 failed earlier table passes. One minus the ratio of mean squared transverse offsets on wins and faults gave 0.860, or −0.180 with shuffled labels. Apply this fraction of projected offset divided by flight time as an additional input to CL442. This explicitly favors the original tool center. Keep it separate from the learner without a supplied centering rule.

| View and angle | CL449 | Fitted | Shuffled | Unit gain | Maximum horizontal displacement at contact in mm, original → fitted |
|---|---:|---:|---:|---:|---|
| Aligned −2° | 7 | 7* | 4 | 7* | 84 → 39 |
| Aligned +4° | 5 | 6* | 3 | 9* | 81 → 72 |
| Outside −2° | 10* | 9* | 5 | 5 | 77 → 34 |
| Outside +4° | 4 | 6* | 3 | 7 | 94 → 48 |

*Active at the cap. Measure displacement from the release in the horizontal plane across all contacts, including after credit ends. The first screen passed and outside lost one prior flight in one case. The aligned fit trails unit geometry. Reject the learned advantage and stop here. No retuning. See [CL449](../cl449_async_views/README.md) for replay. Run `python -m scripts.continual.native_batch contact_support_trials 0 1` then slots 2 and 3. Primary, 132.64 CPU seconds.
