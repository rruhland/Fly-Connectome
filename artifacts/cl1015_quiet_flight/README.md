# CL1015 · Observe a passive bounce without starting the arm

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/quiet_flight.py) · [Scoring](../../scripts/continual/quiet_flight_score.py) · [Results](results.json)

**All 13 missed drops gave a calibration observation.** Mean absolute error fell from .89° to .61°. Seven estimates improved and six worsened. A single large improvement in CL1012 contributed heavily. Pooled reduction remained .49° summed after removing the best case.

After the observation ends, require no verified release and no change to the issued posture. Look for descent in both cameras. Measure a near-paddle low in the external view, a rise of at least one apparent radius and renewed descent. Estimate lateral drift on the first arc with [CL965](../cl965_arc_drift/README.md), subtract incoming drift when estimable and convert using the previously learned slope. Use the hidden tilt only to score. No movement, permission change or synthetic grant.

| Panel | Misses | Prior error | New error | Better / worse | Later retrievals | Later error before / after |
|---|---:|---:|---:|---:|---:|---:|
| CL1006 | 5 | .81° | .53° | 4 / 1 | 4 | .65° / .89° |
| CL1012 | 8 | .94° | .66° | 3 / 5 | 4 | 1.37° / .87° |

The retrospective nearest-view replay kept the observed actions and images fixed and substituted only new labels. Six of eight subsequent estimates worsened. The largest benefit came when 101232 reused 101231, cutting error from 4.01° to .64°. [CL1016](../cl1016_after_wait/README.md) tests actual play, including a policy that consults the new lesson only where another measured flight is unavailable.

No lesson on eight held descents or 80 archived [CL872](../cl872_local_contrast/README.md) negatives, even when testing the estimator independently of their original permission. Those negative recordings are short and have no continuing free bounce. This gives no evidence of safe release or identity. Keep [earlier failures](../cl1014_release_stage/README.md) visible.

Run `python -m scripts.continual.quiet_flight_score`. 2.56 Python CPU seconds. Simulation only.
