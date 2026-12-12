# Available rate does not reliably move the impact inward

**Stop this correction.** The new allocation failed on all seven flagged TT775 approaches. An independent review found that eight real failures sent the ball downward and that each hit low on the blade. This motivated an intervention on the signed vertical error remaining after the existing TT754 response. The −65 mm threshold was chosen after inspecting historical examples. It selected six actual misses and one win in TT775, compared with one miss and six wins in TT754. That distribution shift matters for preserving earlier skills.

On ordinary movements at cue +10, project the TT754 stroke using TT691. For flagged shots request another 25 mm downward translation of the face in its own plane. The drive control repeats the bounded TT752 response using the updated prediction. The rate variant solves for changes in actuator commands within the remaining rate bounds and maps them back to feedback drives using the TT750 linear dynamics. The reverse control changes the sign of the rate objective. The implementation checks that the linear response in the two coordinate systems agrees under this conversion. The motor forecast and rehearsal use richer dynamics.

| Rehearsal panel | Actual original | Modeled original | Extra drive | Rate | Reverse |
|---|---:|---:|---:|---:|---:|
| TT775 | 1/7 | 2 | 2 | 0 | 1 |
| TT754 excluding slow | 6/7 | 5 | 4 | 3 | 2 |
| TT768 ordinary | 0/5 | 0 | 1 | 0 | 2 |
| Distinct public windows | 7/15 | 7 | 6 | 3 | 4 |

The median nominal drive saturated just three of 50 command components. The predicted vertical offset improved 10.2 mm for the extra drive and worsened 3.4 mm for the rate variant. The rate variant removed four modeled wins without rescuing a fault. Original grade agreement was 11/15, below the 75% minimum. There was no native trial. Future experiments should first establish which failed approaches can be saved with a different movement from onset.

[Protocol](protocol.json) · [Report](summary.json) · [Code](../../scripts/experimental/tt777_rate_slack.py). Run `python -m scripts.experimental.tt777_rate_slack run`. The comparison used 8.25 CPU seconds after setup.
