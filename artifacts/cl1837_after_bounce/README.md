# CL1837 · Can the arm catch a miss after seeing the rise?

**Keep the existing player.** The first two rising packets were a poor basis for changing a movement. On the next read a new estimate helped compared with continuing to rely on the first pair. A smooth correction then rescued one of the 24 terminal faults of [CL1829](../cl1829_reply_effect/README.md) while preserving all 156 previously legal follow-ups. On the two other histories the same correction gained five and displaced one. Measured rapid turns decreased, but jerk per speed rose slightly. One particularly stable gain came from acting on a false rise before table contact. No evidence that carrying the new calibration helps.

[Protocol](PROTOCOL.md) · [First decision](DIRECT.md) · [Renewal](INNOVATION.md) · [Other histories](CHALLENGE.md) · [Smoothness](TRAVEL.md) · [Checksums](files.sha256)

![Every changed award after the next apparent rise reading, reissued at nine heights](shifts.svg)

## Paired native test

Reconstructed the 24 gradual CL1829 histories, including gradual velocity revisions, selective early preparation and the player's ordinary optical updates. The inherited tracker is assisted. Reissued all 21,443 commands from the public stream, checking the player's requests and memory. On an independent native court replayed the final point of each game, accounting for all 21,235 writes on points with offers. Checked each joint observation and the event digests. The remaining 208 writes are earlier feeds without a playable shot. Captured the native state at every follow-up cue plus the player's entire proposed movement as of read four.

Each comparison starts from that cue and identical incoming state. Issue a single change to the acquired CL908 movement on the first pair of consecutive rising packets following visible descent, with increasing height. The action uses the current packet, camera-derived rotary model and learned response to commanded joint rates. Project the ongoing movement to the optical crossing of the blade plane. For a predicted offset over 65 mm with at least five reads to go, map the displacement toward a 50 mm radius to a joint displacement by a damped linear fit, penalizing changes to depth and face direction. Distribute travel over the available reads with a squared sine pulse. Retain the original drive commands after it. The [readout](../../scripts/continual/after_bounce.py) has no teacher, trial search, hidden state or gradients. CL908 used offline demonstrations. The body response is fitted on separate CL909 play.

The [native evaluator](../../scripts/continual/after_bounce_native.py) checks the original award, contact and historical joint readings, then reissues each distinct tape in an independent evaluator. At nominal height, the original movement and each changed one have identical physical and observational prefixes through the decision. At the two shifted heights we change incoming height by ±1 mm at the cue and keep every write fixed. Stable means legal on all three. When nominal awards differ, check six intermediate shifts, at .25 mm intervals. The probes on one arrival are correlated. Changed trajectories are isolated reissues, with no new camera feedback after choosing the correction and no credit for later play. **These numbers are follow-up counts, not streaks.** No opening substitutions, full modified games, qualification, sealed starts, standard player changes or hardware tests.

## First rise pair and learning

[States](cuts.npz) · [Replay checks](cuts.json) · [Reissues](trials.json.gz) · [Results](results.json)

163 of 180 follow-ups supplied the pair, a median eight reads before the later inbound measurement. Raw changed 44 movements at a median 12.6 reads before estimated interception. The active early forecast includes any previous velocity or scalar revision. It receives the same rise signal as the new forecast.

| At the rise pair | Changed | Touched | Legal | Gained / lost | Stable | First six games, legal |
|---|---:|---:|---:|---:|---:|---:|
| Unchanged | 0 | 166 | 156 | 0 / 0 | 146 | 23 |
| New packet | 44 | 155 | 146 | 1 / 11 | 134 | 23 |
| Early forecast | 26 | 167 | 157 | 1 / 0 | 147 | 23 |
| Opposite joint change | 44 | 163 | 149 | 0 / 7 | 137 | 23 |
| Carry / frozen / reset / cold | 41 / 43 / 41 / 46 | 155 | 147 | 1 / 10 | 134 | 23 |

The new learner fits six forecast errors from public observations with a ridge prior. The target is the later visible inbound arrival estimate, available on all 163. Fit the prior on 152 CL909 follow-ups. Carry updates across all 24 games. Frozen never updates. Reset restores that prior each game. Cold starts empty and keeps updating. Each predicts before updating from the same historical observation stream. These are off-policy predictions and direct effects at matched prefixes. No claim of active continual improvement.

Average absolute error in units of 30 mm lateral, 30 mm height, 10 ms, and .15, .15 and .25 m/s over the first five eligible readings per game (93 total) was .590 carry, .586 frozen, .586 reset, .617 cold, .698 raw and .400 early. Carry failed the 10% improvement requirement. The first forecast was .218 for all three trained arms and .238 cold. All four gave the same nominal awards. The new calibration could change commands but did not improve outcomes over frozen.

## Same time, different evidence

[Native records](wait.json.gz) · [Comparison](wait.json) · [Other histories](challenge.json.gz) · [Other results](challenge.json) · [Event timing](timing.json)

After seeing several predictions below the table, required departure from simple drag and gravity extrapolation of the velocity by at least 1 mm/s before y = −1.34 m. This happened on the very next read on every eligible case, 148 of 180 CL1829 and 194 of 228 from CL914 carry and CL1102 original. The comparison therefore cannot distinguish this threshold from waiting one read within the eligible set. Use that new forecast, hold the first pair estimate until the same time, or use the earlier forecast then. The last diagnostic on CL1829 supplies the later visible label ahead of time and is unavailable to the controller.

| History | Forecast | Height MAE, mm | Changed | Legal | Gained / lost | Stable |
|---|---|---:|---:|---:|---:|---:|
| CL1829 | Unchanged | — | 0 | 156 | 0 / 0 | 146 |
| | First pair held | 72.4 | 41 | 145 | 1 / 12 | 133 |
| | New reading | 13.0 | 29 | 156 | 1 / 1 | 147 |
| | Early | 18.9 | 26 | 157 | 1 / 0 | 147 |
| | Later label | 0 | 30 | 157 | 1 / 0 | 147 |
| CL914 + CL1102 | Unchanged | — | 0 | 180 | 0 / 0 | 166 |
| | First pair held | 90.4 | 66 | 171 | 4 / 13 | 153 |
| | New reading | 11.8 | 51 | 184 | 5 / 1 | 168 |
| | Early | 21.8 | 49 | 180 | 1 / 1 | 166 |

The [challenge](../../scripts/continual/after_bounce_challenge.py) uses disjoint historical start IDs and each earlier player's own CL908 movement including its original fourth-read revision. Neither had CL1829's early preparation or speed trigger. The preselected early forecast at the first pair scored 180, with one gain and one loss. Reversing that motion also scored 180 with zero changed awards. Both failed advancement. The newer reading did better on both panels, 89 → 92 in 113 CL914 shots and 91 → 92 in 115 CL1102 shots. Net +3 after omitting the best game, +1 across the first six starts per panel. Gains occurred on four prior contacts and one complete miss. Measured rapid reversals per second over the 85 affected comparisons rose .932 → 1.059 and jerk per speed 512 → 531 s⁻². On the 54 affected CL1829 comparisons these also rose, .913 → .999 and 523 → 537.

**The strongest catch came from an incorrect optical inference.** Of 342 renewed readings, two arrived one control read before the actual recorded bounce and two at its step. CL1102 start 13, leg two was an early one. Renewed height .378 m vs later .971 m. The joint change brought the blade center about 10 cm lower at closest approach, recovering zero to nine wins across heights. The held estimate also got all nine. The only other premature case, CL1829 start 8, leg three, remained a fault. Timing and true physical quantities are grading data only. A velocity innovation cannot establish table contact.

## Can the correction be smoother?

[Motion test](../../scripts/continual/after_bounce_travel.py) · [Trials](travel.json.gz) · [Scores](travel.json)

Exploratory follow-up after seeing the above results. Preserve the per-axis sum of the added movement and the same onset and end. Fit rates with the smallest sum of squared second differences, holding two writes on each side fixed. Clipping changed cumulative command totals on two of 80 interventions, by norms .107 and .021 command units. Compare with restricting corrections to predicted offsets between the face radius of 76 mm and 96 mm, one ball radius farther. This retained eight and 19 interventions. Measure all five joints over the same minimum length from the cue on each of the 29 and 51 affected shots. Motion figures apply only to these matched intervals. Rapid means a second reversal within three reads with adjacent magnitudes above .001. Jerk per RMS speed is in s⁻².

| History | Motion | Legal / stable | Issued jerk per speed | Measured jerk per speed | Measured RMS rad/s | Measured rapid turns/s |
|---|---|---:|---:|---:|---:|---:|
| CL1829 | Unchanged | 156 / 146 | 409 | 496 | 1.445 | .747 |
| | Pulse | 156 / 147 | 436 | 521 | 1.458 | .920 |
| | Filter | 157 / 148 | 368 | 499 | 1.462 | .632 |
| | Edge only | 157 / 148 | 410 | 498 | 1.447 | .862 |
| | Edge and filter | 157 / 148 | 399 | 499 | 1.448 | .690 |
| CL914 + CL1102 | Unchanged | 180 / 166 | 433 | 498 | 1.536 | .919 |
| | Pulse | 184 / 168 | 490 | 532 | 1.546 | 1.149 |
| | Filter | 184 / 169 | 409 | 499 | 1.550 | .788 |
| | Edge only | 182 / 167 | 435 | 505 | 1.539 | .755 |
| | Edge and filter | 182 / 168 | 419 | 494 | 1.539 | .755 |

The filter protected start 19, leg seven and kept the gain at 23, leg nine on CL1829. Removing that start erases the gain. CL1102 start 22, leg three still fell from nine to eight successes, losing nominal. **Reject promotion.** A next test could learn whether commands also preserve exit direction at marginal contacts. On new histories compare paired effects of changing the blade normal and translating its center while excluding predicted pre-bounce reversals. Preserve matched controls for delay and the old forecast. Do not use these 408 arrivals as independent confirmation.

## Reproduction

From table-tennis revision `153c2c6b6` with these additions, verify from the repository root. The [tests](../../tests/test_after_bounce.py) include prefix consumption, update order, independent priors, displacement, pulse boundaries, controls and paired outcome reconstruction. For regeneration in a separate copy, keep the five plans and start without generated CL1837 records. Each stage pins inputs including earlier timings. Repeated CPU measurements change hashes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1837_after_bounce/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_after_bounce.py
# Regeneration only, in the separate copy
taskset -c 3 .venv/bin/python -m scripts.continual.after_bounce_capture
taskset -c 3 .venv/bin/python -m scripts.continual.after_bounce_native
taskset -c 3 .venv/bin/python -m scripts.continual.after_bounce_score
for module in innovation challenge travel
do
    for stage in run score
    do
        taskset -c 3 .venv/bin/python -m scripts.continual.after_bounce_${module} "$stage"
    done
done
taskset -c 3 .venv/bin/python -m scripts.continual.after_bounce_timing
```

17 tests passed. Recorded CPU seconds were 262.62 for reconstruction, 76.72 and 3.17 for the primary comparison, 40.98 and 2.33 for renewal, 75.42 and 2.76 for the challenge, 49.77 and 1.21 for the filter and 2.40 for timing. With three test runs using 6.64 s, total 524.00 s from unrounded measurements. Excludes brief exploratory inspections, checksums and some serialization after internal stamps. Usage cost unavailable.
