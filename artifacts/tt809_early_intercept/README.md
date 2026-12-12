# Is it early enough to restore edge contact?

A fresh Astra review found 18 historical ordinary TT788 offers with a forecast radius of at least 84 mm after the +10 corrections. All 18 failed. At +6 a forecast of at least 85 mm flagged 16 of those 18 but also 41 successes. Test whether early action would have helped even if given the later warning.

Extend the TT803 impulse through 14 commands. Compare TT788, TT806, issuing the first four corrective increments before recomputing TT806 on the resulting body, carrying all fourteen increments, and reversing all fourteen. Rehearse from the public approach with recorded camera readings to +10 and propagated encoders.

| On 66 historical flags | Legal | Saved vs TT806 | Lost vs TT806 | Rescues in extreme subset |
|---|---:|---:|---:|---:|
| TT788 | 41 | 1 | 7 | 0 |
| TT806 | 47 | 0 | 0 | 0 |
| Prepare | 43 | 5 | 9 | 0 |
| Whole | 45 | 6 | 8 | 1 |
| Reverse | 18 | 1 | 30 | 0 |

The TT788 replay agreed with 58 of 66 actual grades. Eight native failures in the first 30 of a streak had an extreme +10 forecast and failed both baseline rehearsals. Only one, lateral, was rescued by either intervention. **Stop before training a warning.** These are rehearsal scores, including the TT806 column. Runtime 14.74 CPU seconds.

[Protocol](protocol.json) · [Results](summary.json) · [Code](../../scripts/experimental/tt809_early_intercept.py). Run `python -m scripts.experimental.tt809_early_intercept run`.
