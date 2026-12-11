# Can the pupil learn short two-rate movements?

Yes on this selected panel relative to TT503. **The gain did not transfer to the [independent TT553 comparison](../tt609_segment_transfer/README.md).** Keep TT553.

[TT606](../tt606_compression/README.md) showed that two rates over a five-tick block can retain substantial assistance when the correct movement is supplied. Here the arm acquires 4,672 such movement examples from 12 earlier [TT476](../tt476_teacher_capacity/README.md) teacher releases, separate from these 16 pupil arrivals. The teacher provides demonstrations in training only. During practice, the first two commands are averaged for each of five axes, then the last three. A local affine fit on the closest 80 observations maps current camera position and velocity, encoders, reference errors and measured joint increments to the two signed rates. The arm refreshes this prediction every five controls during the first 20 incoming controls. Each issued action respects the reference and actuator bounds. One pupil uses these rates directly, the other mixes equally with ongoing TT503 feedback. A visible exit ends the intervention, then TT503 handles the next receive. All branches share the preceding TT503 movement and same public cue.

| Previously played later arrivals | Legal | Repaired | Kept | Next legal / offered |
|---|---:|---:|---:|---:|
| TT503 | 8 | 0 | 8 | 4/8 |
| Two rates | 9 | 3 | 6 | 7/9 |
| Equal mix with TT503 | 11 | 4 | 7 | 11/11 |

Each first award drew a real opponent reply. The mix passed the preassigned gate for testing transfer. The following ball depends on the arm's earlier action. The 11/11 measures conditional continuation here, with only eleven observations. It cannot estimate a long streak. These are training diagnostics on the TT603 panel. The fitted memory was fixed during assessment.

[Plan](protocol.json) · [Learned movement memory](movements.npz) · [Results](summary.json) · [Independent replay](signed.json) · [Policy and training](../../scripts/experimental/tt607_joint_segments.py)

Fit and example extraction took 2.6 CPU s. The 32 branches cost 83.7 CPU s excluding startup. The audit recomputed each prediction from the recorded public observations and reissued all five changed legal outcomes in the mixed arm, 1,691 signed controls. All matched the recorded events and placements under native physics with CAD clearance.

```bash
# Only for a clean output directory, to regenerate the model and assignment
python -m scripts.experimental.tt607_joint_segments design
for i in 0 1 2; do python -m scripts.experimental.tt607_joint_segments run --part "$i" & done
wait
python -m scripts.experimental.tt607_report
```
