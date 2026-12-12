# Is there room for a late change of aim?

**Stop this family.** On 32 native TT708 receipts with a public TT699 forecast at least 60 mm off-center, shifting the drive's aim toward the expected ball gained three legal returns. The requirement was four. Even choosing among all nine movements in hindsight would rescue eight of fourteen original faults, below ten. Two of three failed openings had a successful alternative.

| Drive input | Legal | Rescued | Spoiled |
|---|---:|---:|---:|
| Unchanged | 18 | 0 | 0 |
| Toward predicted offset | 21 | 4 | 1 |
| Away | 16 | 1 | 3 |
| Left | 14 | 2 | 6 |
| Right | 19 | 5 | 4 |
| Lower | 19 | 2 | 1 |
| Higher | 18 | 1 | 1 |
| 55 mm closer | 16 | 2 | 4 |
| 55 mm farther | 22 | 4 | 0 |

Reissued each historical approach once per point using 28,265 signed prefix commands, stopping at every flagged cue +10. Checked the exact body posture, previous encoders and integrated references there. TT708's camera estimate remains fixed at that decision. The directed drive adds 40 mm along the forecast paddle-to-ball displacement in the paddle plane when reading out the TT655 drive. The six fixed changes are 40 mm sideways or vertically and 55 mm in depth. Every evaluation issued up to ten commands with live body feedback, then held to a public award. No access to later observations by the drive readout.

Verified unchanged issued actions over the common active interval, all 32 original legal labels and exact landing coordinates on the 18 original successes. Checked identical incoming flights in every branch. Reissued 73 short tapes including all changed outcomes, requiring matches in native events, duration and award. These short diagnostic branches do not test the next shot or certify a complete streak. The best fixed row was seen after testing. No selection or promotion on these records.

The completed branches took 303.6 CPU seconds. The first execution stopped at a type mismatch between a native tuple and a JSON list of equal coordinates. [Original design](initial.json) and [amended design](protocol.json) retain identical assignments, actions and criteria. The totals exclude that failed startup and repeat.

[Results](summary.json) · [Native runner](../../scripts/experimental/tt711_optical_reach.py) · [Audit](../../scripts/experimental/tt711_report.py)

```bash
for i in 0 1 2 3; do python -m scripts.experimental.tt711_optical_reach "$i" & done
wait
python -m scripts.experimental.tt711_report
```
