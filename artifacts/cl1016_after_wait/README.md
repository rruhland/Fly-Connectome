# CL1016 · Better alignment after a miss, no extra successful pairs

[Protocol](PROTOCOL.md) · [Experiment](../../scripts/continual/after_wait.py) · [Verification](../../scripts/continual/after_wait_score.py) · [Results](results.json)

**All policies succeeded on the same 19 of 26 fresh drops.** Always admitting the passive measurement improved initial blade tilt from .86° to .51°. It gained just one active hit and raised rapid measured turns by 10.3%. Keep this observation experimental.

From each of [13 unstarted drops](../cl1015_quiet_flight/README.md), reconstruct all prior command receipts and frame times including joint response and blade flex. Preserve the actual history. Independently offer one new drop in the same room, one with the external camera and room changed, and one held descent in the new view. Hold the grip and wrist mount fixed. The two releases after each history share its assigned restitution but differ in arrival and image timing. The original failed release still counts.

Only the latest missed observation changes between conditions. The learner either admits the observed correction, skips it or admits the wrist image labelled with the earlier prediction. The fourth policy selects the measured branch only if the skip branch would have no compatible measured flight at this wrist view. Its decision uses only the public cue at the common start. All traces with the same quantized posture were checked for equality. Both controls produced identical joint traces.

| Memory | Recalls of latest miss | Same view pairs / 13 | Changed pairs / 13 | Through fourth / 26 | Active hits | Mean absolute blade tilt |
|---|---:|---:|---:|---:|---:|---:|
| Measured | 24 | 9 | 10 | 15 | 70 | .51° |
| Skip | 0 | 9 | 10 | 14 | 69 | .86° |
| Predicted | 24 | 9 | 10 | 14 | 69 | .86° |
| Only without prior flight | 4 | 9 | 10 | 14 | 70 | .61° |

Measured changed the quantized posture on 18/26. The extra hit disappeared after omitting the largest gain. Over 33.47 matched active seconds, measured vs skip gave 15.78 vs 15.45 turns/s, 2.24 vs 2.03 rapid turns/s and jerk per speed 692 vs 675. The selective policy passed motion checks. All had four missed launches, zero held starts, zero early writes during play and zero blade settling flags.

Each new attempt costs 3.83 simulated seconds including 10 idle, 30 preparation and 75 observation ticks at 30 Hz. Including the preceding failed attempt costs 7.67 seconds per sequence, 199.33 seconds over 26 separate two-attempt sequences vs 99.67 for follow-ups alone. This excludes initial session calibration and earlier experience. Thirteen source histories are shared across conditions, so these are conditional outcomes. The controls do not demonstrate readiness for physical use.

On 101629 the passive estimate corrected the nominal angular error from 3.81° to .64°. The third hit still occurred at −33 mm/s with 30 mm rise. [CL1017](../cl1017_next_contact/README.md) examines this across the two earlier panels.

Run `python -m scripts.continual.native_batch after_wait 0 1 2 3` then `python -m scripts.continual.after_wait_score`. 836.13 Python CPU seconds excluding Node.
