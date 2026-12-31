# CL1957 · Can a higher, slower return buy time?

**Keep the standard player.** A new opening drive delayed all 24 landings in training. The physical opponent met the ball a median 14.3 cm nearer the net. Time from our hit to the next incoming reading grew by one control step, below the required three. Median time left to reach the ball fell by 0.17 steps. In a second group, the drive also cost one previously legal opening at ordinary height. Stop before additional games.

[Plan](PROTOCOL.md) · [Training](FIT.md) · [Transfer decision](TRANSFER.md) · [Results](results.json) · [Contacts and source pins](contacts.json) · [Checksums](files.sha256)

![Paired timing differences on 24 opening interventions](timing.svg)

## What the opponent did

The [responsive trial](response.json.gz) used every recorded CL909 opening. Each started from the same public learning history, launch, opponent card and camera as its ordinary comparison. TT2260 played the actual changed flight. Each branch ended after the second earned return or a fault. Serves earned zero. No opponent miss occurred. A second public learner reissued every changed sequence of joint commands. A separate native replay reproduced the events. These 24 pairs use training starts and do not establish performance in fresh matches.

| Interval | Paired median change in reads | After removing greatest recovery gain |
|---|---:|---:|
| Our hit to legal landing | +2.50 | +2.50 |
| Our hit to opponent contact | +0.38 | +0.38 |
| Our hit to first inward reading | +1.00 | 0.00 |
| First inward reading to forecast plane | −0.17 | −0.18 |
| Our hit to next forecast plane | +0.07 | −1.52 |

There are 60 reads per second. The first public inward reading has forward velocity below −0.85 m/s following the opening award. The ordinary player forecasts arrival at y = −1.53 m when it issues the stroke. In the 22 pairs where both policies touched the reply, median time from the first reading to **actual contact** fell 1.19 reads. Both policies spent time settled before the cue in all 24 starts. The median was 55.5 reads each within .02 rad of home and moving less than .002 rad per read. The opponent's median changes in contact location were −.143 m along the table and +.063 m upward. A fixed receiving line overestimated the extra time available.

Second returns rose from 22/24 to 23/24. On the two gains, starts 16 and 17 counting from zero, the interval to first inward reading **shrank** by 6.125 and 4.125 reads. On the loss, start 20, that interval grew by 10 reads, the most of any pair. Only 6/24 gained at least three reads before seeing the reply and retained the previous time after seeing it. The two saves do not support the proposed timing mechanism.

All 24 opponent replies were legal on both sides. All 24 intended targets matched and neither side used a fallback. The observed changes between the first and second incoming shots varied by axis. This small sample cannot establish 99% reliability or equal diversity in future play.

| Measure | Ordinary range | Revised range | Changes out of 24, ordinary / revised |
|---|---:|---:|---:|
| Lateral landing, m | −.33 to .22 | −.23 to .25 | 10 / 8 |
| Depth, m | .55 to 1.30 | .48 to 1.28 | 10 / 8 |
| Inward pace, m/s | 2.41 to 5.08 | 2.32 to 4.60 | 16 / 13 |
| Angle, degrees | −6.74 to 7.62 | −7.16 to 9.18 | 5 / 2 |
| Rise, m/s | 1.96 to 3.44 | 1.96 to 3.53 | 2 / 6 |
| Spin magnitude, rad/s | 7.85 to 32.63 | 4.84 to 33.03 | 19 / 18 |
| At least two non-spin axes | | | 16 / 15 |

Changes use CL213 thresholds and the full spin vector. Over 5,862 common steps, actual RMS joint speed rose from 1.030 to 1.066 rad/s. Measured rapid reversals rose from 2.917 to 2.979/s. Issued rapid reversals stayed zero. Measured jerk divided by speed fell from 979 to 976 s⁻², issued from 2,021 to 1,970. The modified decision took a median 1.28 ms. No change to guards, command limits or difficulty.

## Can the arm steer its own return?

The [local controller](../../scripts/continual/rally_airtime.py) kept the first four writes. It applied a smooth change to five joint rates around the estimated contact of the learned CL908 stroke. It used a public forecast, current reference and previous optical arm calibration. A local linear fit maps the desired change in launch to paddle tilt and surface drive speed. Joint commands remain within ±.8. There is no online search, simulator truth, backpropagation or access to opponent intent. The inherited optical gain continues to learn from public observations. The new tilt scale is fixed after practice. This test isolates acquired movement, with no claim of a separate continual-learning gain.

All 24 CL909 openings retained all three awards under each initial direction change. Median departure changes were −.232 and +.233 m/s laterally, −.149 and +.111 m/s forward, and −.167 and +.071 m/s vertically. The intended sign appeared in 19 to 24 cases per direction. Combining slower and higher motion exposed elbow saturation. The [second fit](../../scripts/continual/rally_airtime_fit.py) shifted tilt to the wrist and shoulder near the elbow stop.

The [training screen](screen.json) compared 23 tapes including the ordinary movement at all 24 openings and first follow-ups. It selected the qualifying opening change with greatest median estimated time gain at a 1.45 m receiving line. The selected scale was .26 m/s each way with half of the nominal drive correction. It predicted 4.30 extra reads on CL909. Every opening moved in the intended combined direction and 20 were both slower and higher. The median changes were −.169 m/s forward and +.236 m/s upward. Applying the change indiscriminately to the next incoming shot displaced two nominal wins and two shifted wins. The locked rule uses it only for the first offer with more than four inward readings.

| Matched starts | Touch | Legal at 0 / −1 / +1 mm | Legal at all heights |
|---|---:|---:|---:|
| CL909 ordinary opening | 24 | 24 / 24 / 24 | 24 |
| CL909 learned opening | 24 | 24 / 24 / 24 | 24 |
| CL909 ordinary first follow-up | 23 | 22 / 19 / 22 | 19 |
| CL909 unguarded first follow-up | 23 | 20 / 19 / 21 | 17 |
| CL914 ordinary opening | 24 | 24 / 23 / 24 | 23 |
| CL914 learned opening | 24 | 23 / 22 / 23 | 22 |
| CL914 ordinary or guarded first follow-up | 21 | 20 / 20 / 22 | 18 |
| CL914 unguarded first follow-up | 21 | 19 / 20 / 21 | 17 |

The [transfer](transfer.json.gz) changed all 24 CL914 openings. The intended combined direction held in all 24, with 22 both slower and higher. Median changes were −.273 m/s and +.184 m/s respectively. Start 7 had landed at x = .742 m near the sideline. The altered stroke cost its nominal and −1 mm awards. Start 21 lost its +1 mm award. No previous loss was repaired. This blocks the responsive transfer test. The follow-up rows use their original incoming shots with the earlier opening held fixed. The height tests shift the ball at the cue with identical commands. They are correlated stress tests.

## Historical check

[CL582](../cl582_return_pace/README.md) had trouble controlling speed. [CL934](../cl934_reply_effect/README.md), [CL1109](../cl1109_reply_contrast/README.md) and [CL1829](../cl1829_reply_effect/README.md) gave little evidence for predicting the next opportunity from earlier changes. The [CL1109 replay analysis](pairs.json.gz) retained 66 paired changes from 108 comparisons, excluding 30 unchanged, ten without two awards and two without delivery. Of those 66, 64 received matching next targets. Median absolute departure differences were .037, .118 and .060 m/s along x, y and z. The slower member had no median extra time to first inward reading and .22 reads more afterward. The ten historical groups received 1,174 legal follow-ups with one fallback. In the selected pairs the two groups had 53 and 55 multi-axis changes and zero fallbacks.

## Verification

Use table-tennis d12f21f8a with CL1951 from 19bac871a or a later compatible revision. The [source list](contacts.json) pins 111 inputs. The local studies checked 3,600 movement and height combinations. The camera trial checked 5,891 actions. Moving a simulator import into the historical command left all measurements unchanged. The audit verifies the original [locked historical file](pairs_earlier.json.gz), its [source change](earlier_pair_import.json) and the independent rerun. Timing values vary with CPU load. About 350 CPU seconds including analysis, retries and tests. Usage unknown. No fresh or sealed roster, hardware, standard-player or score-rule changes.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1 MUJOCO_GL=egl
sha256sum -c artifacts/cl1957_rally_airtime/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_airtime.py tests/test_high_window_player.py

# For regeneration in a clean copy with the three plans, pairs_earlier.json.gz
# and earlier_pair_import.json in the study directory.
for part in pairs trials fit score transfer response report evidence
do
  taskset -c 3 .venv/bin/python -m "scripts.continual.rally_airtime_$part"
done
```
