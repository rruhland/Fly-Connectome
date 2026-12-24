# CL830 · A calibrated starting pose helped the nominal first drop

[Protocol](PROTOCOL.md) · [Observations](observations.json) · [Generation](../../scripts/continual/body_level.py) · [Control](../../scripts/continual/body_level.cjs) · [Replay](../../scripts/continual/body_level_score.py) · [Results](results.json) · [Tests](../../tests/test_body_level.py)

**Use [CL833](../cl833_fixed_direction/README.md) for the controlled comparison.** This original screen passed, but independent review found that CL753 remembers the direction of the first shoulder excursion. On 82803, 82807 and 82812, preparation reversed the residual for later movements. Two of the three extra pairs occurred on these releases. Even zero alignment fills the camera history with actual poses before release. All four level starts gave different initial camera packets from the old no-preparation control. The command on 82804 also changed.

## Initial test on 12 CL828 first releases

| Input | Active second | Pairs | Through four | Active / in band | Edge / open at 2 s | Speed °/s | Jerk / speed s⁻² | Reversals / moving s |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| No preparation | 8 | 3 | 2 | 15 / 7 | 10 / 1 | 13.68 | 650 | 15.65 |
| CL829 visual estimate | 9 | 6 | 4 | 25 / 7 | 6 / 3 | 14.42 | 662 | 15.00 |
| Exact initial pitch | 10 | 6 | 5 | 27 / 7 | 5 / 3 | 14.50 | 662 | 16.53 |

See [CL828](../cl828_drive_gain/README.md) for definitions and supplied priors. Visual preparation gained pairs on 82803, 82806 and 82812 and runs through fourth on the first two, both rigid. No displaced pairs or fourths. All three missed 82805 without early activations or responses in the four held waits. The preparation itself moves before the wait and assumes independent clearance.

The estimator sees five static frames per case with arm and wall 300–303. Play uses the same camera placement but the original simplified rendering with walls 20–23 and no visible housing. Each estimate sets a bounded [CL802](../cl802_learned_ready/README.md) pitch reference, followed by the same online controller with continuous actuator and blade history. Exact assistance supplies initial pitch only. Its residual reached .422° at reduced gain. Worst visual residual was .884°. Peak preparation movement across a read was .418° visually and .385° with exact assistance. Neither showed motion over the last six preparation intervals. [CL832](../cl832_ready_settling/README.md) traces earlier motion.

Motion columns are medians **during play**. Median total reversals increased from 11.5 to 17.5 with visual adjustment. Median path after expiry was 1.63, 1.46 and 1.32° over unequal durations. Median observed onset was 300 ms in all three. Measure .17° departure from the measured starting posture, since a persistent offset from the target can masquerade as early motion. The inherited target-based onset is retained separately for audit.

Use [CL829 settings](../cl829_gripper_reference/README.md). Run `python -m scripts.continual.body_level` then `python -m scripts.continual.body_level_score`. About 125.0 Python CPU seconds excluding Node. Verification regenerates all calibration captures, reissues commands and reconstructs contacts. No hardware validation or live safety change.
