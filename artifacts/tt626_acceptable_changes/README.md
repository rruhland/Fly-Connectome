# Can a direct policy learn from sets of acceptable corrections?

**Stop at the action coverage check.** A small change to three commands offered a nominal solution that worked at three strengths for 13/22 misses. This fell one short of the 60% threshold. Twelve misses had at least three such alternatives, above the 40% breadth threshold. The 16 reserved physical approaches remain unused.

The hypothesis is that demonstrations need only agree on something acceptable. An instructional model can supply a set of acceptable changes on each of the pupil's own approaches. One could then alternate between selecting a coherent target per approach and solving for a shared direct joint feedback function. That needs adequate action coverage first.

Use all 24 historical TT568 stock streaks, taking the first two successes where available and the misses within the first eight offers of each point. This yielded 37 successes and 22 faults, separate from the TT623 training cases. Replicate the stock public camera and body trajectory once per point. Starting ten controls after the visible cue, add one of 32 five-axis changes to the next three signed commands with normal clipping. Test 75%, 100% and 125% of the same dose. In this training diagnostic we supply the remainder of the actual signed pupil suffix. A live pupil could respond differently after a change.

| Original native label | Cases | Nominal unchanged legal | Any option at middle dose | Any option across all doses | Median acceptable directions |
|---|---:|---:|---:|---:|---:|
| Paid | 37 | 35 | 37 | 37 | 28 |
| Fault | 22 | 0 | 14 | 13 | 5 |

All 5,723 nominal training trials used 86.3 CPU seconds within 199.6 CPU seconds of tracked collection. The held TT565 cases have 16 distinct parent starts and 16 distinct physical incoming fingerprints. Two different continuation shots used release 15252 under different draws. No held release overlaps training. No new qualification start or deployed intervention was used.

[Protocol](protocol.json) · [Results](summary.json) · [Collection](../../scripts/experimental/tt626_acceptable_changes.py) · [Audit](../../scripts/experimental/tt626_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt626_acceptable_changes "$i" & done
wait
python -m scripts.experimental.tt626_report
```
