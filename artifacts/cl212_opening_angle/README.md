# CL212 · Better heading estimates tied the simple wide-shot rule

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/opening_angle.py) · [Audit](../../scripts/continual/opening_angle_score.py) · [Results](results.json)

For each opening, use the camera track, two encoder and reference samples, and the default TT2051 stroke to forecast the blade direction. The predicted horizontal impulse becomes one additional feature of a linear heading estimate. Apply at most one .06 rad wrist turn at onset. Practice on the other openings using the first five outgoing camera packets of stock and both signed turns, as available. Every choice during testing precedes the feedback. Native results and other actions are visible only to the scorer.

| Rule | Earlier 48 legal / stable | Later 32 legal / stable |
|---|---:|---:|
| Original | 40 / 31 | 23 / 19 |
| CL139 wide serve turn | 44 / 36 | 25 / 22 |
| Incoming optics alone | 44 / 36 | 25 / 22 |
| CL203 face | 43 / 36 | 25 / 22 |
| CL211 face | 44 / 36 | 25 / 22 |
| CL211 with continued updates, wins only or faults only | 44 / 36 | 25 / 22 |

The local model reduced mean absolute lateral error at y = .67 m on visible stock departures from .103 to .078 m on the first group and .251 to .211 on the second. Direction signs were right on 44/47 and 28/31. This extrapolates farther ahead than CL211. The body model used 37 and 67 earlier strokes respectively, excluding every destination launch. Native outcomes are from the CL144 and CL145 records. Stable means the same action also succeeded at both ±1 mm displacements of initial height. The online model retained the in-sample awards, with zero added or lost nominal wins vs the fixed wide turn in either panel.

**Stop this heading rule.** The predicted direction adds little when the chosen control only handles cross-table errors. No changed controller or claim of fewer immediate failures in fresh games.

Recount with `OPENBLAS_NUM_THREADS=1 PYTHONPATH=.:src .venv/bin/python -m scripts.continual.opening_angle_score`. CPU 2.43 seconds including input checks.
