# CL1817 · The first 133 ms and the last eight writes

**An early response is missing from these simulations under the same commands.** Replay the first seven public Desk 65 pitch requests from each of the eight Reactive 8 activations through each of 68 simulated responses. The real shoulder briefly moved against the command by one or two encoder counts. At read four, none of the 544 pairings did. Do not infer a cause or a hardware fix from eight recordings on one installation.

![Shoulder and elbow displacement on the same commands](direction.png)

[Matched command data](matched.json.gz) · [Replay](../../scripts/continual/motion_reserve_match.py) · [Simulated actuator](../../scripts/continual/motion_reserve_match.cjs) · [Chart](../../scripts/continual/motion_reserve_plot.py) · [Public records 51–58](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv)

## Hold the commands fixed

The public CSV records offsets from Ready. Replay its rounded pitch targets with the sign and joint configuration of every CL1812 and CL1813 offer. Confirm simulated responses by first replaying their own preparation and issued histories, recovering all 68 measured pitch windows exactly on trace entries 10 through 25. The target interval uses nominal 30 Hz with the first measurement at zero. Real read four spans 132.59–133.73 ms. Neither the crossing of multiple releases with the same arm nor repeated setup configurations provide independent replications.

| Source at read four | Shoulder change | Positive | With elbow ≤−1° | Closest shoulder with elbow ≤−1° |
|---|---|---:|---:|---:|
| Desk 65 | +.09° to +.18° | 8/8 | 8 | +.09° |
| CL1812 from rest | −1.32° to −.09° | 0/160 | 87 | −.35° |
| CL1813 from rest | −1.32° to −.09° | 0/384 | 108 | −.53° |

Rounding the targets to counts or first advancing each simulation through its own preparation and 16 initial reads changes none of the positive counts. At read three all eight physical recordings were positive, alongside 15 of 544 from rest. At read five none was positive in either source. A pure delay on an isolated joint starting at rest could give a plateau. A short opposite motion could reflect loading from other axes, preload, timing, sensor reference or an unmodeled transient. Test changes to elbow load and shoulder delay separately, matching later travel. Require the direction and time course to transfer across unseen drops and periods of comparable elbow motion. Preserve all safety limits.

## Different opening motions in play

As in [CL1432](../cl1432_opening_phase/README.md), historical Reactive 8 targets the first approach. The current simulated players prepare for the next encounter. All eight activated real trials initially requested upward motion in the three pitch joints. All 20 CL1812 and 47 of 48 CL1813 activated in simulation and initially requested downward motion. Seed 181311 never activated. The median across drops of the median signed pitch encoder change after six reads was −1.405°, +1.758° and +1.494° respectively.

Median time from simulated start until the first physical collision was 40 ms and 35 ms. One and three starts were already at or past that collision. The first collision gave ≥66 mm rise on all 68 with upward speed below 1 mm/s. It receives no power credit. Desk recordings offer no physical test of this dip, recovery or the assumed first rebound.

## Ability to steer on the sixth lift

All six-power cases in [CL1812](../cl1812_bounce_discovery/README.md) span only two releases. In the last eight writes strictly before lift six, compare the three pitch joints with the absolute and relative position limits and the rate and acceleration caps (8 counts per interval and 4 counts per interval squared). Measure each axis at each write once for the union. The simultaneous limit direction matters. Reaching a cap restricts some correction directions, while other changes can remain possible.

| Seed and controller | Min position reserve, counts | At acceleration cap | At either cap | Final three radial offsets, mm | Final three upward ball speeds, m/s |
|---|---:|---:|---:|---|---|
| 181209 individual | 12 | 20/24 | 21/24 | 8, 35, 71 | 1.40, 1.39, 1.34 |
| 181209 frozen | 16 | 20/24 | 21/24 | 6, 18, 34 | 1.33, 1.37, 1.42 |
| 181209 average | 18 | 19/24 | 19/24 | 8, 23, 36 | 1.30, 1.33, 1.33 |
| 181206 average | 16 | 24/24 | 24/24 | 35, 11, 25 | 1.35, 1.24, 1.18 |

The individual motor still supplied lift but had about 5 mm left to the edge. Test gradual earlier steering against zero, constant and reversed signals. Measure actual issued divergence, lateral movement on the following flight, power and smoothness. The two-second records cannot establish indefinite play. Retrospective diagnosis, 69.65 CPU s, no changes to any player or hardware.

[Protocol](PROTOCOL.md) · [Results](results.json) · [Code](../../scripts/continual/motion_reserve.py) · [Tests](../../tests/test_motion_reserve.py) · [Checksums](files.sha256)

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) and the referenced earlier artifacts. Run from the repository root in a separate copy with this study’s generated outputs absent, retaining the protocol.

```sh
git cat-file -e aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91:artifacts/real_bouncing/desk65/readings.csv
.venv/bin/python -m scripts.continual.motion_reserve
.venv/bin/python -m scripts.continual.motion_reserve_match
.venv/bin/python -m scripts.continual.motion_reserve_plot
.venv/bin/python -m pytest -q tests/test_motion_reserve.py
```
