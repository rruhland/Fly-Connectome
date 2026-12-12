# Live calibration of the TT645 finish

**No promotion.** On 24 historical TT595 openings, TT645 gained four but lost two against the original TT553. It missed the required 21 paid and at most one loss. The short-history model also exceeded its two-error budget. This calibration does not estimate complete streak length.

| Opening policy | Legal | Powered replies | Legal next returns |
|---|---:|---:|---:|
| TT553 | 16/24 | 16/16 | 12/16 |
| TT612 overlap | 20/24 | 19/20 | 13/19 |
| TT645 prior | 18/24 | 17/18 | 14/17 |

The first ten commands matched stock on every approach. At cue +10 only public inputs go to the learned prior, which issues bounded rates for up to ten ticks. Control reverts to TT553 at optical exit or cue +20. The report checks every issued reference during the intervention and separately reissues all six changed tapes under native physics. Events and placements matched, with no clearance penetrations. Branches used 72.2 CPU seconds, command verification 17.7 and isolated grading 1.0.

The training grader recognized four of six actual faults. It falsely rejected the gain at 14085 and missed both new losses at 9160 and 9662. See [TT649](../tt649_forecast_gap/README.md) for the paired error analysis.

[Protocol](protocol.json) · [Results](summary.json) · [Replay](signed.json) · [Direct controller](../../scripts/experimental/tt648_native_finish.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt648_native_finish "$i" & done
wait
python -m scripts.experimental.tt648_report
```
