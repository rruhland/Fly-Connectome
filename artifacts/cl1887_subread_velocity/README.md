# CL1887 · Would a second encoder signal help the next lift?

**27 December 2026 · Stop before control practice.** Five velocity readings separated two simulated ways of moving between encoder samples under favorable timing. Aging the same readings by 8 ms cut correct three-way classifications from 43 to 19 out of 63. More importantly, after either three or five readings, **one movement per drop could match the best powered-hit count on all three motion paths**. Perfect knowledge of the path would add zero to that particular hindsight ceiling. Choosing a good movement from the public history remains open.

[Original plan](PROTOCOL.md) · [Follow-up plan](MENU.md) · [Sensor grades](summary.json) · [Movement grades](menu-summary.json) · [Hindsight audit](audit.json) · [Checksums](files.sha256)

![Clock sensitivity and hindsight lift counts on short simulations](timing.png)

## Why consider a different reading?

The reference [LeRobot SO-101 follower](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/robots/so_follower/so_follower.py#L55-L60) specifies STS3215 motors. Its [register table](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/motors/feetech/tables.py#L83-L90) lists read-only position at 56 and velocity at 58, with [sign-magnitude encoding](https://github.com/huggingface/lerobot/blob/v0.4.4/src/lerobot/motors/feetech/tables.py#L206-L223). [Feetech's SDK](https://github.com/ftservo/FTServo_Arduino/blob/64922cda46e56b21b8c1d9e830d936a1941645ae/src/SMS_STS.cpp#L139-L178) can decode both from a cached status block. These sources establish an interface. They leave the installed hardware, measurement method, update clock, noise, age and additional delivery cost unknown. [Desk 65](https://github.com/rruhland/Fly-Connectome/blob/aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91/artifacts/real_bouncing/desk65/readings.csv) lacks this velocity field.

[CL1746](../cl1746_between_reads/README.md) preserved every position at 30 Hz while changing pitch motion between reads. Its ahead and behind paths add or subtract x²(1−x)² of the interval's travel for fractional progress x through its first 32 ms. These preserve endpoint slopes. **Even a perfect instantaneous speed reading at the endpoint cannot distinguish them.** A trailing window ending at the same time may capture a difference. We simulated that possibility by subtracting separately rounded angles, 4096 counts per turn. A full control interval again erases the distinction. If the window spans a symmetric portion of the warp, its two endpoints also have equal warp, apart from quantization effects.

## Learning and transfer

On each receipt the [observer](../../scripts/continual/subread_velocity.py) compares the three actual count changes d with the three synthetic velocities v in counts per control interval. Accumulate d·(v−d) and divide by accumulated d·d with a floor of one. This fits the signed fractional difference between the reported rate and the travel over a whole interval. Reset the sums at activation. No truth enters this online statistic. **Offline training** uses the three simulated path labels to set one mean per path at a 16 ms window. Select the closest mean after three or five reads. Fixed means learned from [CL1741](../cl1741_timing_margin/README.md) combined control transfer to [CL1884](../cl1884_short_flight/README.md) online control without refitting. Both players had prior bounce practice. This tests within-movement identification and a prior, with no cross-drop updates.

The [replay](../../scripts/continual/subread_velocity_replay.py) checks the unchanged contact records, equality of all five joint positions at every read and the independent pitch reconstruction at 600 Hz within 10⁻⁹ degrees. Original commands, image histories, expiry, disturbance and force law stay fixed. All 48 earlier and 24 short offers count for play. Two on each panel never activated. 173710 and 188424 expired before the fifth active receipt. This explains the change from 46 to 45 earlier fifth-read samples relative to exploratory work. CL1884 was held out of this fit and had already been examined for other questions. It is a development test.

On short flights with three readings, the 16 ms estimate ranked behind above ahead with probability .924, but classified only 35/66 correctly. Among 21 with the second physical contact before expiry, median remaining time was 137 ms. By five readings it was **70 ms**, with only 12/21 exceeding two further control intervals and one coincident with contact. Median lead to the third contact was 194 ms on 20. On the longer earlier tapes, median lead to the second was 140 ms after five reads.

| Synthetic observation after five reads on 21 short offers | Rank probability | Correct of 63 |
|---|---:|---:|
| Position only, instantaneous endpoint or 33⅓ ms difference | .500 | 21 |
| Fresh 8 ms | .845 | 33 |
| Fresh 12 ms | .995 | 43 |
| Fresh 16 ms | .982 | 43 |
| Fresh 20 ms | .973 | 44 |
| 16 ms aged 4 / 8 / 16 ms | .986 / .584 / .011 | 43 / 19 / 12 |
| One receipt late / duplicate every second | .834 / .865 | 21 / 27 |
| Multiply by .8 / 1.2 | .982 / .982 | 21 / 26 |
| Invert sign / reverse the completed prefix | .018 / .656 | 21 / 21 |
| Shift the three count origins by +.25, −.25, +.375 | .968 | 45 |
| Freeze at read three on the same 21 | .921 | 33 |

Rank probability compares every behind score to every ahead score with half credit for ties. Classification includes base. The 63 cases are three counterfactual versions of 21 offers. These and the 441 comparisons are dependent. Fresh 16 ms classified base, ahead and behind correctly on 12, 18 and 13 of 21. On a separate cubic response outside the three classes it called nine base, eight ahead and four behind. The 8 ms case missed the required .65 three-way accuracy even though it passed .80 ranking. These results assume stable timing within each replay. Unmeasured filters and jitter could alter them.

## Physical opportunity

Count consecutive contacts beginning at the second physical contact with blade speed above 50 mm/s, rise at least 45 mm and contact before expiry. Changing only the path from base to ahead to behind gave 66 / 65 / 66 powered lifts earlier and 9 / 9 / 8 on the short panel. On 188413 the third rise fell from 47.1 to 44.0 mm on behind. A one-count, one-target change to one pitch axis had 13 legal alternatives across the 22 active offers after three reads and 26 across 21 after five. None gained or displaced a power. No second-contact speed changed by 10 mm/s. At five reads one base case and two cubic cases reached that change at the third contact. Only six and twelve offers respectively allowed any such pulse.

The [separate mechanical test](../../scripts/continual/subread_velocity_menu.py) therefore widened the choices. Keep the prefix and reproject [CL1885](../cl1885_short_lift/README.md) self, 111 donors at three timings and 588 synchronized extremes under the original braking, age, position, speed and acceleration limits. Also include unchanged. Reproduce every CL1885 activation grade. Inactive and expired offers keep their recorded scores. Count distinct commands within each offer. Compare one hindsight choice per offer shared across the three paths with the sum of each path's own best score. Totals span 24 offers × three paths.

| Cut | Distinct command histories | Best shared / separate at 45 mm | At 50 mm | Offers allowing a pair on all paths at 45 mm |
|---|---:|---:|---:|---:|
| Activation | 17,351 | 44 / 45 | 40 / 40 | 3 |
| Three receipts | 16,352 | 40 / 40 | 22 / 22 | 4 |
| Five receipts | 15,048 | 38 / 38 | 22 / 22 | 4 |

At activation only 188421 needed different choices for all three maxima at 45 mm. No active sensor samples were available then. No cut reached the two-conflict condition for a timing sweep. After five reads, 25 / 14 / 25 / 6 distinct sequences respectively kept pairs on **all three** paths on 188403 / 188413 / 188418 / 188421. Other choices cost powers on eight offers on each path. This ceiling assumes knowledge of the offer's outcomes. It does not rule out a sensor helping a limited player choose, or helping on other bodies, motions, tasks or scores.

## A timing clue selected after seeing outcomes

The [descriptive audit](../../scripts/continual/subread_velocity_audit.py) fixes one menu index across all 24 releases and grades each release by its minimum across paths. **Selection used every outcome in this panel.** Zero-based indices follow unchanged at 0, self at 1–3, donors at 4–336, then CL1885's zero-based extreme grid starting at 337. All tied total maxima are included.

| Cut | Best total vs unchanged | Menu indices | Source or grid parameters (sign, a, b, c) |
|---|---:|---|---|
| Activation | 11 vs 8 | 118 / 151 / 215 | 181340 on time / 182003 on time / 186302 two reads early |
| Three receipts | 10 vs 8 | 360 / 839 / 840 | (+1,0,4,2) / (−1,4,2,5) / (−1,4,2,6) |
| Five receipts | 11 vs 8 | 346 / 741 / 742 | (+1,0,2,2) / (−1,2,2,5) / (−1,2,2,6) |

Grid entries ask all pitch axes for signed eight-count rates for a reads, opposite for b, original for c, then opposite through expiry, before limits. At the three- and five-receipt cuts the tied maxima request the same reversals **seven and nine intervals from activation**. Their actual motion can differ. After five, all three tied choices reach three pairs, with per-path counts 11 / 11 / 11 vs 9 / 9 / 8. They add one power on every path for 188418 and 188421 and one on behind for 188413, with no displaced powers. At 50 mm totals were 7 / 7 / 8 vs 5 / 6 / 6. The extra power on 188421 disappeared.

These are fixed-image diagnostic requests. No change to the player, live system or settings, no physical result, and no evidence of smoothness, timing robustness, active recovery or retention for the selected movements. A next test could train a continuous joint readout on independent histories, then compare its variation with observed flight against a matched fixed-time control. Preserve the stopping rules and measure jerk, reversals, post-stop motion and displaced powers on fresh responsive images. Do not deploy the selected sequences.

## Reproduction

[Sensor records](results.json.gz) · [Movement records](menu.json.gz) · [Scoring](../../scripts/continual/subread_velocity_score.py) · [Tests](../../tests/test_subread_velocity.py) · [Figure](../../scripts/continual/subread_velocity_plot.py)

Use the CL1885 environment from the repository root. Existing numerical outputs are checked in place, or regenerated if absent. The last plotting step regenerates the figure.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
sha256sum --quiet -c artifacts/cl1887_subread_velocity/files.sha256
taskset -c 1 .venv/bin/python -B -m scripts.continual.subread_velocity_replay
taskset -c 1 .venv/bin/python -B -m scripts.continual.subread_velocity_score
taskset -c 1 .venv/bin/python -B -m scripts.continual.subread_velocity_menu
taskset -c 1 .venv/bin/python -B -m scripts.continual.subread_velocity_audit
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_subread_velocity.py
taskset -c 1 .venv/bin/python -B -m scripts.continual.subread_velocity_plot
```

Nine tests passed. The primary run used 49.00 CPU seconds across replay, menu evaluation, summaries, final plot and tests. A second full replay verified the saved numerical outputs and regenerated the figure in 35.43 CPU seconds, for 84.43 total excluding preliminary exploration, development and inspection. All runs used one CPU.
