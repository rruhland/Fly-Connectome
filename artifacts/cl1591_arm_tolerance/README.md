# CL1591 · Dependence on the sign of the shoulder disturbance

[Protocol](PROTOCOL.md) · [Reconstruction and uncertainty](../../scripts/continual/arm_tolerance.py) · [Results](results.json.gz) · [Tests](../../tests/test_arm_tolerance.py)

**Neither of the two five-hit movements survived without the simulated shoulder disturbance in any of 64 refits.** With the original negative sign, 60 and 62 refits kept all five. This dependence is a warning about the simulation. It does not establish which response to expect on the user's arm.

## What the arm fits represent

Reconstruct the [CL1359](../cl1359_step_scale/README.md) linear correction to the original response from public [Desk 65 recordings](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv). Bootstrap ten entire activations with replacement from 41–50. Keep all three joints, all intervals and their order within each activation. Fit positions and differences jointly and leave long-run gain fixed. Only the correction varies. The prior itself used the same ten movements.

Predict signed encoder changes on the eight later recordings from commands. The middle 90% of fits spanned only 150 of 591 measured joint increments, including 11 of 71 command turns and 84 of 258 unchanged commands. Pooling increments, mean absolute error of the single ten-movement fit was .08894° vs .09061° for the elbow-only estimate. At turns it was worse (.10650° vs .10402°). These are fit ranges without measurement-noise allowances. Real arm uncertainty is substantially underrepresented.

## Identical command histories

Rebuild Ready, actuator, spin, contact, flex and pre-activation trajectories from [CL1570](../cl1570_settle_credit/README.md) base and [CL1587](../cl1587_position_play/README.md) carry on the mixed releases. Match original collision records within 1e−7 in SI units and measured positions within 1.83e−14°. Replace the modeled joint response from the held prefix. Rebase the filter's constant input to preserve the held pose and every command increment. Use physical axis order on all installations, including two whose original setup swapped shoulder and elbow. Keep original expiry, all delivered actions and camera decisions. Vary the sign or remove the simulation's repeated [settling disturbance](../cl753_repeat_settling/README.md). The disturbance template itself was taken from record 56. It is an imposed stress, never used to forecast real movement here.

| Mean powered total over 64 fits | Negative | Zero | Positive |
|---|---:|---:|---:|
| Rate player, 24 offers | 19.84 | 22.23 | 23.45 |
| Position player, 24 offers | 21.17 | 21.59 | 20.58 |
| 157020 current adjustment alone | 4.81 | 1.97 | 1.19 |
| Same plus one wrist count | 2.30 | 1.97 | 1.19 |
| Both adjustments and exchanged observer | 2.45 | 1.97 | .88 |
| Same minus one wrist count | 4.91 | 1.97 | .88 |

Last four rows are the single [CL1579](../cl1579_wrist_rounding/README.md) case in both directions. They are excluded from the first two totals. The position player beat the rate player in 60 of 192 dependent fit and sign combinations and tied 37. Mean gain from improved offers was 1.28 and loss from displaced offers 2.01. It trailed in all four setup means. Of offers originally scoring at least one, base retained its full score under every change on 11/18 and carry on 9/15. Neither was tested under new active compensation. No evidence for transfer to a real arm or for intentionally inducing a disturbance.

Run `python -m scripts.continual.arm_tolerance` with the Desk Git object present, earlier data available and new output absent. CPU 46.16 seconds.
