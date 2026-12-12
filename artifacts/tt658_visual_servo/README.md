# When should movement feedback begin?

**The full approach failed.** It tied TT612 and early feedback. The late comparison performed best, saving six of twelve TT553 faults and keeping all twelve of its successes. That comparison was selected after examining the results. [TT659](../tt659_late_confirmation/README.md) checks it separately.

| Native short branch | Returned / 24 | Saved / 12 | Lost / 12 |
|---|---:|---:|---:|
| Stock TT553 | 12 | 0 | 0 |
| TT612 overlap from +10 | 15 | 4 | 1 |
| Optical rates throughout | 14 | 4 | 2 |
| Feedback +0 through +9 | 15 | 5 | 2 |
| Feedback +10 through +19 | 18 | 6 | 0 |
| Feedback +0 through +19 | 15 | 5 | 2 |

At the first public cue and every five controls thereafter up to +15, the optical servo reads the newest incoming estimate if available. Each read predicts ten commands, replacing the remaining ones. TT655's measured body correction acts every control. Outside each intervention the controller uses ordinary TT553. The model used 960 earlier TT476 demonstration sequences at the first three times and 931 at +15. The late comparison includes a new +15 visual update absent from TT655.

The panel includes one matched receive from each of 24 TT568 parent games, deliberately balanced for old faults. The four new policies ran 96 live short TT610 trials in 129 CPU seconds with 1,435 active joint commands verified from public observations. The two historical controls use the same TT634 receipts. Training took 2.65 CPU seconds. No next-shot or complete streak claims.

[Protocol](protocol.json) · [Results](summary.json) · [Direct controller](../../scripts/experimental/tt658_visual_servo.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt658_visual_servo "$i" & done
wait
python -m scripts.experimental.tt658_report
```
