# CL1874 · Why a longer run can cost a second strike

**The cyclic drive often gave up paddle speed on the second strike and recovered it later. A separate sideways warning caught four missing second contacts in the replication, with one extra alarm.** Test whether a small, early lateral correction can actually change contact. Keep the existing players. This offline analysis changed no actions.

![Projected lateral distance versus paddle speed on both panels](returns.png)

## What changed

[CL1869](../cl1869_cycle_entry/PROTOCOL.md) kept the landing controller's opening and sometimes switched to cyclic feedback. [CL1872](../cl1872_entry_repeat/PROTOCOL.md) repeated the comparison with other simulated releases. We rechecked the observation and encoder prefix through the first different write, all nominal scores, both height thresholds and consecutive rises. We used the archived timing variants. Counts include all offers. Each column lists landing → joined.

| Measure | Development, 96 drops | Replication, 24 drops |
|---|---:|---:|
| Cyclic entries / inactive drops | 47 / 8 | 14 / 1 |
| Openings | 86 → 86 | 20 → 20 |
| Through two | 45 → 40 | 15 → 13 |
| Through three | 19 → 20 | 7 → 4 |
| Through four | 0 → 9 | 1 → 2 |
| Through eight | 0 → 0 | 0 → 0 |
| Total consecutive powers | 150 → 162 | 43 → 41 |
| Total with 50 mm height criterion | 145 → 157 | 43 → 41 |
| Sum of per-drop timing minima, 45 / 50 mm | 141 → 144 / 138 → 141 | 43 → 39 / 43 → 39 |
| Consecutive rises at 45 mm ignoring paddle speed | 160 → 177 | 46 → 52 |

All first eligible impacts matched exactly. In 45/47 and 12/14 entries that impact had already occurred by first divergence. In the other four, it followed within 0.2 control read. We skip the initial passive contact and require paddle speed above 50 mm/s, rise at least 45 mm and impact before expiry. A failed strike ends the count even if further contacts follow.

**A tradeoff within a run.** Among matched second opportunities, joined paddle speed fell in 32/37 development cases (mean 169 → 127 mm/s) and all 10 replications (187 → 124). This includes nine of eleven newly gained runs through four. Ten of those eleven first improved at the fourth strike. Two restored a missing contact, seven restored both speed and rise and one restored speed alone. The exception was 186304, already ahead by strike two. Replication drops 187205 and 187208 turned fourth-strike speeds of −126 and −23 into +139 and +120 mm/s. Both reached five.

**Two kinds of lost pair.** Four of eight had no recorded second opportunity under the cyclic drive. Landing made those contacts 72.8–74.7 mm from center. The other four met the ball with speeds of 44.7, 13.9, 48.8 and 42.8 mm/s on 181310, 181321, 181348 and 187207 respectively. All rose at least 73 mm. These four retained at least 19 counts of downward command room on each pitch joint from entry through contact. Their interpolated phases were 0.97–1.02 cycles. On 181348 alone the second power survived 12/13 timing variants despite failing nominally. On 187207 it survived none. On replication 187217 there were six qualifying rises but only two consecutive powers. A rise-only reward misses this failure.

## What the controller could know

The [initial test](PROTOCOL.md) asked whether the public return estimate ran late relative to the oscillator. At entry we read the provisional cue if present. At the next optical count revision we read the updated request. Observer timestamps include 15 preparation intervals. The projected cycle end is the current read plus `(1 − phase) × period`. On the 37 and 10 actual second contacts, revised mean absolute timing error was 0.32 and 0.34 reads versus 0.46 and 0.48 for the oscillator. Yet delays above half a read gave three reads of warning on only 2/6 and 1/2 lost pairs. Entry warned on 1/6 and 0/2, with 14 and five missing cues. For absent contacts we use the paired landing time only as a reference. Both timing screens failed.

After seeing the near-edge landing contacts, we [specified an exploratory check](EDGE.md) based on [CL1818](../../scripts/continual/cycle_reserve_play.cjs). We then [locked a separate test](VALIDATE.md) before opening CL1872. Use only the current public shaft position and velocity, period and phase. Warn when

```
remaining = (1 - phase) * period
abs(shaft.y + shaft.vy * remaining / 30) >= 0.060
```

Position is in metres. An absent target means no recorded contact at index 2, independent of the score. All switched cases supplied a shaft observation. A missing track would abstain. Each cell gives absences caught / alerts on recorded contacts.

| When and how | Development, 10 absent and 37 present | Replication, 4 absent and 10 present |
|---|---:|---:|
| Entry, projected | 9 / 2 | 4 / 1 |
| Entry, position alone | 2 / 0 | 1 / 0 |
| Entry, reversed slope | 0 / 0 | 0 / 0 |
| First revision, projected | 10 / 2 | 4 / 1 |
| First revision, position alone | 7 / 0 | 2 / 0 |
| First revision, reversed slope | 3 / 0 | 1 / 0 |

Median projected lead on true alerts was 8.24 and 8.50 reads at entry, 3.71 and 3.71 at revision (about 124 ms). Missing contacts have no actual impact time. In the four displaced absences, paired landing times were 3.50–3.85 reads after revision. Revision alerts on actual contacts preceded them by 4.05–4.80 reads. Projected magnitude differed from observed radius by 6.8 and 9.0 mm on average. A one-axis estimate can understate radial distance.

The replication passed the locked screen at its minimum of **four absences**. The extra alert, 187212, retained the second at 70 mm but lost the third. No projected alert at either stage flagged a gained run. Ten of 14 absences occurred on both paths, so reverting to landing would leave most unresolved. This is a cue to test actual steering authority, including zero and mirrored corrections. It cannot show that the ball missed because of sideways motion alone or that the arm has time to correct it. Replication used the same simulator family. No demonstration of learning across drops, unseen physical transfer or safety follows.

## Where to smooth

We compared the same five-axis 30 Hz windows in each switched pair using the CL1869 and CL1872 matched lengths, retaining quiet samples. Root mean square jerk divided by root mean square speed increased in both panels. Command ratios rose 571 → 631 and 564 → 653 per second squared. Simulated measured ratios rose 511 → 553 and 502 → 567. Measured speeds rose 18.9 → 20.1 and 19.2 → 20.2 degrees/s. These are pooled diagnostics with different speeds, so a speed-matched intervention remains necessary.

For each third difference, project the three pitch axes onto their common direction and keep the orthogonal residual, pan and roll separately. Assign the difference to its ending read. Before the switch excess energy was zero. From the projected cycle end onward, the common pitch component alone explained 63% and 85% of the total measured jerk energy increase, 81% and 80% issued. All axes in this later interval accounted for 92% and 94% measured. Test a bound on changes in common pitch acceleration specifically during later cycles. Require retained fourth strikes, second speed and post-expiry movement checks. Earlier [CL1827](../cl1827_pitch_slew/README.md) had more rapid turns despite lower normalized jerk.

## Reproduce from the repository root

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1
.venv/bin/python -m scripts.continual.return_phase
.venv/bin/python -m scripts.continual.return_phase_plot
.venv/bin/python -m pytest -q tests/test_return_phase.py
sha256sum -c artifacts/cl1874_return_phase/files.sha256
```

[Input hashes](pins.json) cover the paired records, sources and protocols. [Summary](summary.json) and [dataset](results.json.gz) contain separate development and replication panels. Contacts in this dataset omit the initial passive event. Rates use counts per read around the last read at or before contact. Raw energy arrays are ordered before entry, first cycle, later, each with common pitch, differential pitch and other axes. The analysis, plot and six tests used 6.21 CPU seconds on the final runs including imports. No new simulations, sealed starts, hardware, live changes or altered safety rules.
