# Does the initial camera capture explain failure to transfer?

**No replication.** In the TT634 training panel, an early teacher followed by the ordinary TT553 finish paid 25/25 descending arrivals on even controls but only 11/17 on odd controls. Even controls coincide with scheduled stereo capture. Odd controls use the optical estimate between captures. This difference was noticed after looking at practice results.

| Descending cue | Capture tick | Between captures |
|---|---:|---:|
| TT476 first search with a legal option | 348/370 | 352/373 |
| TT476 search five ticks later with a legal option | 333/370 | 366/373 |
| TT476 landed | 366/370 | 370/373 |
| TT636 carried legal | 37/46 | 38/46 |
| TT636 all four policies legal | 142/177 | 175/210 |

In the 1,220 earlier teacher approaches, availability of a legal option at the second decision favored starting **between** captures. That second decision itself falls on a capture when starting between them. Count missing second decisions as unavailable, 16 across all phases. The final landing rate barely differed. TT476 used an earlier opponent.

The TT636 pooled difference was −3.1 percentage points with a 95% interval of −13.2 to +6.2. Resample the 24 starting assignments 5,000 times with all four policies together. The initial capture advantage needed to proceed did not occur in any policy. This is observational and gives no estimate of changing the physical sensor rate.

[Protocol](protocol.json) · [All groups and intervals](summary.json) · [Audit](../../scripts/experimental/tt637_observation_age.py)

```bash
python -m scripts.experimental.tt637_observation_age report
```
