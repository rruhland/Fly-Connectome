# CL1469 · A posture lesson that changes sign in value

[Protocol](PROTOCOL.md) · [Learner](../../scripts/continual/second_impulse.py) · [Verifier](../../scripts/continual/second_impulse_score.py) · [Tests](../../tests/test_second_impulse.py) · [Results](results.json) · [Recorded camera check](../cl1470_desk_impulse/README.md) · [Attribution](../cl1471_posture_control/README.md)

**Stop the proposed calibration change.** On spinning releases it cost 12 hits. In the paired initially unspun conditions it gained eight with zero displacements. Both livelier panels were launched together before the first total was available. The spinning result crossed the four-hit loss threshold, ending the study before the lower surfaces. No setting was tuned.

## Learning from two observed flights

Estimate the change of sideways speed from the first flight to the second. Identify descent and ascent with side camera marks received while active. On each ascent, use a linear fit to up to 125 ms of position samples. Require 60 ms of support and gaps of at most 85 ms. If both estimates exist, divide their difference by a nominal 3 m/s change in vertical speed and express the implied angle in degrees. Add the previous adjustment, halve to compromise with the wrist estimate, bound at ±2.5° and average with prior lessons and one initial zero. Apply to the next Ready estimate. Missed second contacts cannot supply this signal. A low or underpowered second can teach when the flight is visible. The resulting preparation changes the whole motion and subsequent observations. The original joint learner remains online in both arms of the comparison.

| Livelier releases | Starting estimate | Hits by setup | Total | Drops reaching 1 / 2 / 3 / 4 | Median |
|---|---|---|---:|---|---:|
| Spinning | [Unchanged](../cl1442_renew_motion/README.md) | 5,7,14,15 | 41 | 21 / 13 / 7 / 0 | 1 |
| Spinning | Adaptive | 3,7,10,9 | 29 | 18 / 8 / 3 / 0 | 1 |
| Initially still | [Unchanged](../cl1467_gentle_release/README.md) | 12,10,14,10 | 46 | 31 / 14 / 1 / 0 | 1 |
| Initially still | Adaptive | 14,12,17,11 | 54 | 31 / 16 / 7 / 0 | 1.5 |

Each setup has eight releases and one inactive hold. No scoring on the first collision. One score for each consecutive subsequent rise of at least 45 mm with lift above 50 mm/s. All first offers were unchanged at 1,3,1,2 spinning and 2,2,1,1 initially still. No four or eight. The new learner received 18 lessons with spin and 31 without. Spinning wins increased on three drops and decreased on seven. In the initially still subgroup all eight improvements came on releases four or later. The previous and new measured rapid reversals per second were .456 and .456 with spin, 1.014 and .835 without. Median matched measured travel after expiry fell from 1.411 to 1.358 and from 1.368 to 1.343. All eight holds remained inactive, although their starting poses changed by as much as .703° per pitch joint. These motion summaries cannot establish physical safety.

A persistent change of speed can depend on the stroke, material, incoming spin and contact position. The current rule treats it as evidence of mounting error. It learns only on the subset surviving to a second visible flight. Moving the paddle can change which examples enter memory. A score increase on initially still drops alone cannot show the value of the local associations. The follow-up compares fixed and exchanged adjustments.

## Replay

The production of these development records preserved the original authorization and expiry. The verifier reconstructs each change from earlier marks with an independent line fit, checks to 1e−12 degrees and reconstructs every motion. An initial replay omitted the memory write because the verifier processes individual frames. After restoring the prior history a few recorded cues differed below 1e−14 degrees. Restoring the original NumPy camera coordinate type after JSON import resolved exact equality. No score or action tolerance was relaxed.

Run `python -m scripts.continual.second_impulse SLOT` for 0–3 and 8–11. Verify with `python -m scripts.continual.second_impulse_score FAMILY cl1434` for spin and still, then score with no arguments. Reported generation CPU 410.92 s and successful verification and scoring 82.65 s, excluding failed checks and some subprocess work.
