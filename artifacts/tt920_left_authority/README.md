# Left shots at the tenth camera update

[Protocol](protocol.json) · [Forecast](depth.json) · [Joint rehearsal](summary.json) · [Code](../../scripts/experimental/tt920_left_authority.py)

The [first implementation](first-protocol.json) stopped at a command mismatch, exposing an error in TT918. Restore the TT848 projection ensemble at onset before reading the tenth update. The reconstructed +10 action now exactly matches each of the 153 issued commands on the historical non-slow left cues.

TT859 and TT864 supply earlier observations. Learn the difference between projected landing depth and an optical estimate from the first visible outbound packet before the net. Test on TT877 prior and TT873. One of 41 test shots lacked the outbound packet and contributes only to alert counts. Absolute error measures agreement with optical estimates.

| Model | Mean absolute error (m) | Long faults flagged of 11 | Winning shots flagged | Alerts |
|---|---:|---:|---:|---:|
| TT808 projection | 0.858 | 4 | 5 | 10 |
| Frozen prior | 0.628 | 4 | 0 | 5 |
| Initially empty | 0.717 | 4 | 1 | 6 |
| Continue learning | 0.624 | 4 | 0 | 5 |

All fell short of five detections. Stop the warning rule.

In a separate rehearsal apply ±0.12 to each joint drive in isolation for ten controls. Count a repair only when both the recorded shot and the unchanged rehearsal failed. Baseline agreement was 104/112 on earlier observations and 36/41 later. Even choosing the best perturbation after seeing all ten outcomes gave three repairs earlier and five later, below the thresholds of eight and six. None were issued to the player. Stop this correction.

Run `python -m scripts.experimental.tt920_left_authority run`. Approximately 25 CPU seconds excluding setup.
