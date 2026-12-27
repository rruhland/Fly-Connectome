# CL1651 · The wrist can see the original ball while the side mark switches

[Protocol](PROTOCOL.md) · [Observer](../../scripts/continual/gap_identity.py) · [Replay](../../scripts/continual/gap_identity_score.py) · [Events](events.json.gz) · [Scores](results.json) · [Tests](../../tests/test_gap_identity.py)

**[CL1649](../cl1649_measured_gap/PROTOCOL.md) accepted all 96 shifted returns across its 12 single-gap measurements.** A scaled wrist estimate put the genuine center closer than every one-radius alternative in four of twelve. Learning from earlier offers also achieved four. None of the three reversals passed that comparison under either estimate. Keep the gap observer experimental. This test changed no commands, permissions, expiry or hardware.

## Fixed observations

Reconstruct all 20 CL1649 offers with the actual gap observer. Check every optical sample, previous active choice and all newly accepted timestamps. Eight releases supplied 12 gap measurements. At each such measurement fork the original observer before seeing the returning side center. Replace that mark by a copy shifted one or two held side radii along either axis, positive or negative. All shifted centers stay inside the image. Preserve its apparent radius, the genuine wrist mark, face, stamps, encoder evidence and prefix. Each shift is a separate detector-output intervention. No fake center teaches the model.

Also use all 12 natural and 1,217 single-omission paired opportunities in the [CL1641 archive](../cl1641_velocity_return/README.md). For the latter, remove the immediately preceding side center only for this comparison. The forecast cannot update from the omitted read or candidate read. Each later fork starts from its own original history. The motion check accepted all 12 natural and 1,212 of 1,217 masked authentic endpoints. For each accepted endpoint it also accepted all eight alternatives. On the other five it rejected all eight. These are overlapping opportunities on simulated trajectories, with repeated seeds across panels.

## What the paired views predict

Use the first 12 exposures for held image scales as in [CL1643](../cl1643_wrist_bridge/README.md). Predict the two-dimensional center at the returning stamp using the side anchor two exposures back and the preceding visible side movement. Hold predicts no movement. Velocity continues the side slope, and gravity adds ideal acceleration based on the held radius. The wrist baseline uses the same horizontal continuation with vertical movement from wrist centers aligned to side timestamps by at most one wrist interval. Positions are measured in held radii.

Fit two output corrections by ridge regression with penalty eight, using only earlier measured displacements. Inputs are changes in wrist position, squared vertical position, apparent size, recent movement and timing correction, pitch encoder changes, the prior side motion and a constant. Side-only learning corrects constant velocity with wrist terms removed, using the same teaching positions. Each teacher label is the measured side movement across two intervals. Reset clears all statistics before each offer. Frozen uses only earlier offers in the same group. Carry updates those statistics during the present offer. All clear at panel and setup boundaries. These variants use no external practice.

### Recorded gap endpoints

For the fixed plausibility check accept only an existing CL1649 measurement within one held radius of the forecast. The first two numeric columns count individual indications. The third asks which of the two candidate centers is closer, without a threshold. The final two require the genuine position to beat **every** direction at that shift size.

| Estimate | True retained / 12 | False accepted / 96 | Genuine closer / 96 | All four at 1 radius / 12 | All four at 2 radii / 12 |
|---|---:|---:|---:|---:|---:|
| Hold | 2 | 4 | 71 | 2 | 2 |
| Velocity | 5 | 11 | 79 | 3 | 5 |
| Gravity | 4 | 14 | 78 | 3 | 4 |
| Scaled wrist | 8 | 20 | 84 | 4 | 9 |
| Reset | 7 | 16 | 82 | 3 | 8 |
| Frozen | 7 | 18 | 81 | 4 | 7 |
| Carry | 7 | 17 | 81 | 4 | 7 |
| Side-only learning | 1 | 8 | 71 | 1 | 1 |

**The fixed window has unavoidable overlap.** For forecast error of length d ≤ 1 in radius units, at least one component has magnitude ≥ d/√2. The squared distance to the one-radius candidate along that component is at most 1 + d² − √2 d ≤ 1. Thus accepting a true center necessarily admits at least one of these alternatives. This is a limitation of the registered test. The [all-directions diagnostic](../../scripts/continual/gap_identity_ranks.py) was added after inspection to expose it, without changing any forecasts or thresholds. See [ranks](ranks.json). The raw CL1649 result does not depend on this window.

### Does carrying earlier measurements help?

On the CL1649 measurements, carry and reset retained seven each with only four in common. Carry gained three and lost three. Of the three returns that reversed vertical displacement relative to the incoming side segment, scaled wrist retained zero, reset one and carry two. A direction reversal is an optical observation. Physical contact is unknown.

For fair comparisons use the 972 masked endpoints with all forecast inputs available. An absent wrist anchor or other missing forecast abstains. The 245 excluded opportunities remain in the full scores. Each cell below counts individual candidates. The last column again requires the true center closer than all four one-radius alternatives.

| Estimate | True retained / 972 | False / 7,776 | Genuine closer / 7,776 | All four at 1 radius / 972 |
|---|---:|---:|---:|---:|
| Gravity | 479 | 1,120 | 6,654 | 417 |
| Scaled wrist | 636 | 1,429 | 6,787 | 371 |
| Reset | 648 | 1,498 | 6,834 | 419 |
| Frozen | 622 | 1,484 | 6,736 | 330 |
| Carry | 649 | 1,513 | 6,818 | 381 |
| Side-only learning | 375 | 1,093 | 6,348 | 217 |

* Against reset, carry gained 109 authentic detections and lost 108. Changes by setup were −1, −4, +14 and −8. First-offer carry and reset were identical. Both retained 88 of 150. On 11 comparable natural gaps, scaled wrist retained eight, reset four and carry two.
* Scaled wrist ranked the true center ahead of 1,871 of 1,944 horizontal one-radius shifts but only 1,357 vertical shifts. The horizontal component uses the earlier side movement.
* Among 342 comparable visible reversals, carry retained 229 genuine returns against 214 for reset, accepting 552 shifts against 545. Both beat all four one-radius alternatives in 140 cases. Among 293 turns visible only when the evaluator restores the hidden center, carry beat all four in 135 against 148 for reset. These sets overlap.

The recorded marks cannot establish physical identity. These shifts model a detection switch with the same apparent radius. They do not test texture, segmentation at a real hand, simultaneous loss in both cameras or subsequent control behavior. Neither fixed-camera extrapolation nor prior paired memory supplied a reliable identity check here.

## Reproduce

With the [CL1616 environment](../cl1616_ready_gate/README.md), one BLAS thread and OpenCV 4.12.0, run from the repository root

```sh
sha256sum -c artifacts/cl1651_gap_identity/SHA256SUMS
python -B -m scripts.continual.gap_identity_score
python -B -m scripts.continual.gap_identity_ranks
python -B -m pytest -p no:cacheprovider -q tests/test_gap_identity.py
```

The two evaluators compare against existing outputs or generate them in a copy without those outputs. Full optical reconstruction requires OpenCV. Recorded main evaluation cost 5.92 CPU seconds. Eight tests include perturbation of the hidden and candidate positions and full reconstruction of the camera comparisons.
