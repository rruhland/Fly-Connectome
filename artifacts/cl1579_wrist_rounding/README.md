# CL1579 · One rounded wrist command changed three later hits

[Protocol](PROTOCOL.md) · [Input exchange and verification](../../scripts/continual/wrist_rounding.py) · [Active wrapper](../../scripts/continual/wrist_rounding.cjs) · [Five-hit recipient](branch-0.json) · [Two-hit recipient](branch-1.json) · [Tests](../../tests/test_wrist_rounding.py)

**One wrist count was sufficient in both directions on these two histories.** The difference grew to six counts after five more commands. Later feedback changed and the ball either stayed on the blade or escaped past its edge. The two five-hit runs depended heavily on a simulated disturbance, as [CL1591](../cl1591_arm_tolerance/README.md) found.

## Source of the command

Use 157020 with the correction on that offer alone ([CL1572](../cl1572_credit_horizon/README.md)) and with both offers corrected but the once-only arm estimate ([CL1575](../cl1575_arm_swap/README.md), always). The two histories have the same issued commands and measured pitch encoders through the observation at 500 ms. Their optical forecasts differ. At this read the original player first selects its continuation. The added pitch correction is saturated at +3 on all three axes in both. Exchange each of the time, incoming speed and rebound ratio from the existing forecasts. Recompute the period and the direct joint decision.

| Source of time | Continuous wrist rate over the four speed and ratio combinations | Rounded increment before correction | Issued target, counts |
|---|---:|---:|---:|
| Once only | 4.469–4.480 | 4 | −12 |
| Both with observer exchanged | 4.530–4.541 | 5 | −11 |

The difference in optical time was 0.229 ms. Every comparison followed the time input. This is local sensitivity at a rounding boundary, not the precision needed on every shot.

## Active test

Change only that issued wrist target, keep receipt accounting and resume normal vision and joint learning immediately. An encoder count is 0.08789°. The reader verified the original trajectory up to this command, reissued 121 active pitch choices and checked 582 mechanical records including repeated prefixes, limits and exposure timing.

| History | Intervention | Second contact | Third contact outgoing lateral velocity | Fourth radius | Powered run |
|---|---|---:|---:|---:|---:|
| Once only | Unchanged | 506.67 ms | 123 mm/s | 72.93 mm | 5 |
| Once only | +1 | 506.67 ms | 147 mm/s | Escaped | 2 |
| Both, observer exchanged | Unchanged | 505.00 ms | 139 mm/s | Escaped | 2 |
| Both, observer exchanged | −1 | 505.00 ms | 117 mm/s | 71.16 mm | 5 |

All four counts held at the five rise thresholds 35–55 mm. The changes did not alter the second contact. The later commands of the two winning branches diverged again at read 21. All four movements had three measured rapid reversals over their paired common windows. Tests are exploratory on a single selected simulated launch with .84 rebound, with no neural backpropagation, new training, online improvement or physical evidence.

With the CL1575 environment and generated outputs absent, run `python -m scripts.continual.wrist_rounding SLOT` for SLOT 0 and 1. CPU 23.85 seconds.
