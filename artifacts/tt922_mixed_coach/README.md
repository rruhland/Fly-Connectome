# Training supply differs by arrival

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt922_mixed_coach.py)

Reissue every TT919 combined fault on its original physical approach. Replace the direct controller from the first optical cue with the TT476 training teacher, using public camera and body inputs. Recheck the arrival, then independently replay the resulting commands through the award. Selecting faults uses hindsight and provides no streak credit.

| Actual delivery | Saved | Attempts |
|---|---:|---:|
| Verified high | 4 | 4 |
| Forward low | 0 | 3 |
| Right | 1 | 2 |
| Left | 1 | 1 |
| Ordinary fallback | 1 | 2 |

Seven saves meet the minimum for lesson transfer. The four high lessons justify a test on other launches. The three low failures leave dynamic reachability open. The teacher's failure cannot establish that a delivery was impossible. Reproduce with `python -m scripts.experimental.tt922_mixed_coach run`. 120 CPU seconds.
