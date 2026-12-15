# CL268 · Which mistakes can the arm see and correct?

[Protocol](PROTOCOL.md) · [Audit](../../scripts/continual/stroke_feedback.py) · [Results](results.json) · [Paired native trials](../cl261_range_control/README.md)

Recover the frozen controller's original commands from the public cues of the 85 earned decisions in CL242. Join them to the five movements per arrival in CL261 on the regular surface. Use only the original arm's feedback until the tick of the decision on legality. The saved stream switches from incoming measurements and encoders to forward tracks above .85 m/s. Apply the [CL166](../cl166_impact_readout/README.md) encounter and departure equations unchanged. Native contact, separation velocity and alternative awards are for scoring only.

| Observed outcome | Trials A / B | Optical disk crossing | Forward track | Fifth estimate | Other movement changes award |
|---|---:|---:|---:|---:|---:|
| Win | 40 / 17 | 40 / 15 | 40 / 17 | 40 / 17 | 21 / 8 |
| Failed contact | 4 / 9 | 3 / 7 | 2 / 5 | 2 / 5 | 2 / 4 |
| Miss | 11 / 4 | 0 / 0 | 0 / 0 | 0 / 0 | 0 / 0 |

Measured closest approach was within two ticks of the native contact on all 70 contacts. The stricter disk crossing detected 65/70 with no false positives in the 15 misses. A forward track detected 64/70 with no false positives. All seven observed failed contacts landed on the arm's own half. The other six failed contacts had no qualifying outward reading. An absent reading alone cannot separate these contacts from complete misses.

The fifth estimate was available on 2/2 and 4/4 losses saved by any alternative. Pooled median error against separation velocity fell from .125 m/s on the first packet to .027 m/s on the fifth. On failed contacts with estimates it fell from .288 to .029 m/s. Median fifth error on all measured shots was .027 in both panels, below .465 and .555 m/s for the median change in velocity magnitude measured as the norm of the paired velocity difference under the combined adjustment. Both panels passed.

**Limit of the movement family.** All six recoverable losses can be rescued by the rate change alone. Always changing rate costs seven prior wins. All six have a stable alternative across the nominal and two height perturbations. The other 22 losses include all 15 complete misses. Even perfect choice from these five controls would return only 63 of 85 historical arrivals. This conditional diagnostic cannot be converted into a rally length.

Replay with `python -m scripts.continual.stroke_feedback` under CL161 settings. The audit used .55 CPU seconds. No new simulation or qualification starts.
