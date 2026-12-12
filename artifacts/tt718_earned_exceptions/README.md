# Keep both versions and remember which movement made a difference

**Exact rehearsal succeeded. Transfer missed the criteria.** Storing 22 contexts where the earlier and later TT716 policies earned different outcomes retained 61 of 115 old and 27 of 32 later returns, every success available across the two policies. Before seeing each paired outcome, the memory achieved 54 and 22 respectively. The two policies had already trained on those inputs.

On 22 separate TT568 historical rim approaches, each online choice received only its own binary score. A local memory recalls the nearest recorded difference in signed contact offset, time, projected width and lateral velocity. A successful movement reinforces itself. A fault records a tentative preference for the alternative, which may also fail.

| Policy | Nominal returns | Saved vs drive | Lost vs drive |
|---|---:|---:|---:|
| Unchanged drive | 11 | 0 | 0 |
| Earlier shared correction | 16 | 6 | 1 |
| Latest shared correction | 13 | 5 | 3 |
| Frozen memory | 14 | 5 | 2 |
| Updating memory | 14 | 5 | 2 |
| Update only on success | 14 | 5 | 2 |
| Reset before course | 15 | 6 | 2 |

The three warm memory variants made the same decisions. No evidence of benefit from negative credit or carried memory on new shots. Stop this mechanism. The earlier correction was selected retrospectively for an independent [historical opening test](../tt719_opening_reflex/README.md). No complete games or native claims here.

[Protocol](protocol.json) · [Memory](memory.json) · [Transfer](transfer.json) · [Implementation](../../scripts/experimental/tt718_earned_exceptions.py)

```bash
python -m scripts.experimental.tt718_earned_exceptions train
python -m scripts.experimental.tt718_earned_exceptions transfer
```
