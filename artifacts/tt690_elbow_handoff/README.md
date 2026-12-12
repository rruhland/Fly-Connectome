# Is the elbow setpoint responsible for lost transfers?

**Stop the isolated elbow change.** Moving the elbow to the original stroke's commanded reference recovered ten returns but lost five. The allowed maximum was three losses.

An independent Astra review of TT687 found that replacing the starting arm spoiled 27/53 successful shots with above-median elbow reference mismatch and 9/50 below. That association motivated this intervention. Use the same 103 mixed ball and arm pairs. Reconstruct the ten preparatory commands from successive recorded B references. Over the final five controls change only the elbow command, using a bounded ramp toward A's reference. Keep the same A ball estimate and TT686 movement in all three conditions. The original reissue agreed with 102/103 TT687 labels.

| Elbow preparation | Legal / 103 | Gains | Losses | Median reference gap, mrad | Median measured gap, mrad |
|---|---:|---:|---:|---:|---:|
| Recorded B | 66 | 0 | 0 | 79 | 90 |
| Ramp to supplied A reference | 71 | 10 | 5 | 0 | 59 |
| Ramp to shuffled A reference | 59 | 8 | 15 | 136 | 98 |

The attained angle still differed substantially at handoff even when the commanded reference matched. The altered combinations are synthetic and include repeated B postures. This diagnostic took 10.4 CPU seconds. No learned predictor or live trial.

[Protocol](protocol.json) · [Results](summary.json) · [Implementation](../../scripts/experimental/tt690_elbow_handoff.py)

```bash
python -m scripts.experimental.tt690_elbow_handoff design
python -m scripts.experimental.tt690_elbow_handoff run
```
