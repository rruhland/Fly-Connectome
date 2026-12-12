# Can the preparation transfer when selected at onset?

**The selected rule saved two faults and lost two wins.** In TT957, [TT1047](../tt1047_early_posture/README.md) had saved five and lost one in a subset selected using the later camera reading. On the TT969 transfer roster the camera at onset supplied a trigger for early preparation. The rule did not reach three net gains. [TT1049](../tt1049_live_preparation/README.md) checks the four changed responses under live feedback.

| TT969 historical rehearsal | Original | Position | Position and velocity | Also reference error |
|---|---:|---:|---:|---:|
| Triggered at onset, 42 | 28 | 27 | 28 | 31 |
| All 139, acting unconditionally | 115 | 117 | 116 | 120 |
| Retrospective +6 unusual subset, 53 | 30 | 31 | 32 | 35 |

All numbers count legal returns among approaches whose unchanged rehearsal matched the original award. The native prefixes were restored for **142** approaches. The unchanged rehearsal disagreed on rows 39, 88 and 121. Two of those were among the 44 triggered approaches. The groups in the table overlap.

The trigger checks whether the first camera projection of lateral position and height exceeds the [TT1046](../tt1046_clock_support/README.md) standard distance cutoff. It uses no future observation. The nearest-neighbor movement bank, target fit, six-control inverse and all limits are unchanged from TT1047. No transfer launch appears in the 3,085 examples. Each drive uses encoder feedback while the camera-dependent continuation follows its historical drive. This is a matched single-response experiment.

The full state control saved four and lost one among triggered cases. Using it on every shot would spoil an opening. It was a comparison rule, and selecting it after inspecting this roster would require new evidence. Keep the deployed policy unchanged.

[Plan](protocol.json) · [Results and snapshot digests](summary.json) · [Source](../../scripts/experimental/tt1048_preparation_transfer.py) · [Tests](../../tests/test_tt1047_early_posture.py)

Run `python -m scripts.experimental.tt1048_preparation_transfer run`. The 24 numbered cut files store evaluator-only physics snapshots at onset in point and approach order. The scorer checks the public encoder position at each restored cut. Prefix acquisition used 142 CPU seconds. Scoring and readout preparation used 15 more.
