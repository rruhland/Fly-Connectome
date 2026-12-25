# CL1027 · Opening timing alone kept half the saves

[Protocol](PROTOCOL.md) · [Controller](../../scripts/continual/opening_clock.cjs) · [Run](../../scripts/continual/opening_clock.py) · [Replay](../../scripts/continual/opening_clock_score.py) · [Results](results.json)

**Reject the opening-only change.** It kept two of four additional runs through contact four, lost one active pair and still increased rapid reversals by 21%. After the first provisional opening or a recognized rebound, fall back to 50 ms for all new estimates. The wrist uses 50 ms throughout. Earlier observer state and the provisional deadline survive the switch.

| Four previously studied sessions | Fixed | Opening only | [Full calibration](../cl1025_session_clock/README.md) |
|---|---:|---:|---:|
| Active pairs / 48 | 29 | 28 | 29 |
| Through fourth | 22 | 24 | 26 |
| Active hits | 122 | 123 | 129 |
| Missed starts | 8 | 8 | 8 |
| Preparation flags / 52 | 6 | 5 | 7 |

Retained 101208 and 101216. No fourth gained on 101204 or 101247, with an active pair lost on 101247. On matched play, rapid turns/s 2.73 vs 2.25 fixed, turns/s 16.30 vs 16.00 and jerk/speed 708 vs 691. No early commands or activations on four held descents per arm. Two-second supervised simulation with passive first contact.

Relative to fixed, three Ready origins differed, 38 first command changes were in pitch and seven releases had no command change. Relative to full calibration, eight origins differed. With identical origins 26 first changes were pitch, four roll and five both, with five identical sequences. Continuous history makes later changes depend on earlier results. This experiment tests sufficiency, and leaves later timing and wrist steering confounded with each other.

Run `python -m scripts.continual.native_batch opening_clock 0 1 2 3` then `python -m scripts.continual.opening_clock_score`. 235.05 Python CPU seconds excluding Node.
