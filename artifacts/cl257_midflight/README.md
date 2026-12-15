# CL257 · What should change after seeing the bounce?

[Protocol](PROTOCOL.md) · [Capture](../../scripts/continual/midflight_capture.py) · [Motor](../../scripts/continual/midflight.py) · [Branches](../../scripts/continual/midflight_trials.py) · [Scoring](../../scripts/continual/midflight_score.py) · [Results](results.json)

The CL242 player starts a direct joint movement before seeing the ball rebound. Retain the demonstration retrieved at that time. After descent, take the second consecutive rising inbound observation before the CL223 measurement region. Recalculate the joint target and clock using the original local body map from the current reference. No rollout in the player. One correction at most. Missing or late observations leave the original commands intact.

Replayed all 85 earned shots from 28 launches of the earlier frozen player. The cue was present on 50/55 in A and 27/30 in B. Median time to original contact when available was 179 and 206 ms. Check incoming packets, original actions up to the correction, unchanged suffix under identical prediction, correction before contact and original awards. All learning arms start empty for this new residual in each panel and keep the practiced CL242 motor. Use recursive least squares to predict the difference between the updated forecast and the later incoming optical measurement. Use only measurements and award signs from the actual player, after the current choice. The future row gets the later label early for diagnosis only.

| Correction | A legal / stable | B legal / stable | Rescued / displaced combined |
|---|---:|---:|---:|
| Unchanged | 40 / 36 | 17 / 13 | 0 / 0 |
| Full direct | 36 / 33 | 14 / 10 | 3 / 10 |
| Reversed | 36 / 35 | 14 / 11 | 0 / 7 |
| Timing alone | 42 / 37 | 19 / 14 | 5 / 1 |
| Full with carry | 39 / 35 | 17 / 13 | 6 / 7 |
| Reset each launch | 37 / 33 | 15 / 10 | 5 / 10 |
| Wins only | 38 / 36 | 18 / 14 | 6 / 7 |
| Faults only | 35 / 32 | 15 / 12 | 4 / 11 |
| Future optical label | 41 / 38 | 19 / 14 | 6 / 3 |

Stable requires legal under the nominal and both ±1 mm replay perturbations. These are individual shots after historical prefixes. Divergent continuations are excluded.

**Retire direct full correction.** It reduced median position discrepancy against the later measurement from 18.55 to 14.83 mm on A and 26.22 to 21.65 mm on B, yet lost legal returns on both. Carry added two over reset in each panel, while remaining one behind unchanged overall and tying wins only. Position discrepancy with carry worsened to 60.58 mm on B. No general benefit established.

The secondary timing change gained two per panel and retained one per panel after dropping its most favorable launch. [CL258](../cl258_timing/README.md) checks it independently. A more accurate forecast alone does not guarantee a better movement.

Under CL161 settings run python -m scripts.continual.midflight_capture for missing cuts, then python -m scripts.continual.midflight_trials 0 and 1 separately, then python -m scripts.continual.midflight_score. 1,805 native branches, 206.88 CPU seconds including capture.
