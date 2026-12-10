# TT541 — learned 30 Hz optics in 24 fresh full streaks

The unchanged TT538 half-frame model improved the typical fresh streak with no extra exposures, but it shifted returns from lateral rallies to compact ones. Total legal returns did not increase. The model learned to estimate a missing optical observation from previous genuine stereo, not to learn or choose a motor strike. The near controller stayed frozen.

## Fresh paired result

| Streak measure | Original 30 Hz | Learned 30 Hz |
| --- | ---: | ---: |
| Actual legal returns, all powered and answered | 109/133 offers | 109/133 offers |
| Typical streak (median) | 1 | 2.5 |
| Zero-return starts | 4/24 | 3/24 |
| At least five | 7/24 | 9/24 |
| Longest streak and individual point | 22 | 14 |
| Compact returns | 50/62 offers | 75/87 offers |
| Compact median | 1 | 6.5 |
| Lateral returns | 59/71 offers | 34/46 offers |
| Lateral median | 1.5 | 2 |
| Lateral starts reaching five | 4/12 | 2/12 |

There were 10 paired gains, six paired losses, and eight ties. Compact went 7/2/3 and lateral 3/4/5. The width-stratified bootstrap 95% interval was −2.33 to +2.17 for mean streak difference and −1 to +4.5 for the median difference. Both roles completed every legitimate assigned streak. There were no no-feeds, opponent misses, lets, or timeouts, so there was no opportunity to use the unchanged preassigned reserve. The learned role cut the longest lateral point on 15781 from 22 to 7. It is a useful optical result, not evidence to replace the standard pupil across both widths.

This is the full original TT537 24-start draw, registered before reading its results. The model fit and its cutoff are byte-identical to TT538. The separate disabled-adapter native sentinel matched all 217 commands, 109 original RGB/public packets, all events and placements, and the native referee. On ordinary play the common physical prefixes matched 2,249 even images and optical packets exactly. The existing TT537 legality, opponent, measured-seed and continuation code was used directly. [Pre-registration](protocol.json) · [Sentinel evidence](stock-pass-through.json) · [Full score and timing receipt](results.json)

## Real independently matched ball gains

All 24 first incoming trajectories were identical. Twenty formerly paid openings stayed legal and powered, three stayed failed, and lateral 6725 became legal and powered, extending the point from 0 to 3. Across 50 matched receipts with the same prior physical preparation, the other two true saves happened on the second ball of compact 3989 (point 1→9) and compact 2965 (point 1→13). Both drew a powered reply and a further legal near return. Forty-one matched receipts paid both ways, six failed both ways, and none lost an otherwise legal return. Later trajectories in the longer/lost points diverge and are not repeated versions of the same incoming ball.

## Real clock cost

No odd image was rendered. Exactly one stereo pair was rendered per two controls, with the ordinary final odd-length rounding. The model emitted 56 inferred odd readouts in 19 of 24 points, 40 in compact and 16 in lateral. Eight other possible surface crossings were outside its learned visible support. The measured model evaluation cost was 0.065 CPU seconds across 13,258 controls (4.92 μs/control).

| Timing measure from TT537's real path | Stock | Learned |
| --- | ---: | ---: |
| Mean full control CPU time | 13.97 ms | 14.53 ms |
| Mean full control wall time | 14.20 ms | 14.78 ms |
| Mean wall time to issued command | 9.51 ms | 9.76 ms |
| Full wall control above 16.67 ms | 48.8% | 49.6% |
| Wall time to command above 16.67 ms | 29.3% | 32.2% |

These timing figures follow each role's actual physical workload on the shared host. Later flights and the far side differ, so the total difference is not an isolated readout overhead or a hardware real-time claim. The isolated tiny forecaster evaluation and the absence of added camera exposures are the direct cost evidence.

```bash
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt541_half_frame_streaks seal
taskset -c 3 python -m scripts.experimental.tt541_half_frame_streaks play --core 3
python -m scripts.experimental.tt541_half_frame_report
python -m pytest -q tests/test_tt541_half_frame_streaks.py tests/test_tt538_learned_half_frame.py tests/test_tt537_dense_streaks.py
```

## Independent native verification

The signed controls alone reproduced compact 2965's 1→13 and lateral 15781's 22→7, including exact scored events, placements and active opponent behavior. No camera or near policy ran in these reissues. On 2965 the second arrival was exactly the same and both arms touched it. Only the learned condition returned it legally and received a powered reply. On 15781 the original first five matched arrivals all paid under both conditions. The first altered command was clock 437 and the large later loss was not an immediate opening failure. The four signed replays had zero penetrations in 36,256 monitored native substeps and checked their terminal configurations. The closest sampled clearance was 15.61 mm. [Independent signed receipts](signed-witness.json)

## Retention on the same older points as TT542

The fresh panel met the registered condition to test all 24 originally paid TT489/TT503 starts. The forecaster remained frozen. The real-image shutter comparison is an independent result furnished by TT542 on the exact same original tapes, not an additional TT541 training mode.

| Retained cohort | Original stock | Learned half-frame | Actual-image shutter |
| --- | ---: | ---: | ---: |
| Actual legal returns / offered balls | 118 / 142 | 103 / 127 | 101 / 125 |
| Powered answers | 117 | 102 | 100 |
| Median streak | 4 | 4 | 2.5 |
| Paid first playable arrival | 24/24 | 23/24 | 21/24 |
| Zero-return streaks | 0 | 1 | 3 |
| At least five | 9 | 9 | 7 |
| Compact returns | 71 | 57 | 79 |
| Lateral returns | 47 | 46 | 22 |

All 24 first playable flights were exactly matched across the three roles. They included assignments whose first service did not provide a playable feed. All roles kept the three actual no-feed points and recorded one won legal return after a failed far answer. The learned model had 10 paired gains, seven losses, and seven ties. It rescued three later matched balls but lost the exact formerly paid first playable ball 5049 at an actual touch. It protected far more old lateral play than the shutter but did not retain the old total or its stronger compact tail. These older outcomes and the mixed fresh width result argue against general promotion despite the narrow, real successes.

The retained learned role incurred no odd renders and 4.38 μs mean model CPU per control. Old stock files do not have per-control timing or RGB hashes, so no like-for-like timing comparison is claimed there. The shared TT542 native baseline sentinel reproduced its actual signed actions, events, placements and legal clock. [Retained learned results](retention/results.json) · [Exact three-role first-playable ledger](retention/same-roster-comparison.json) · [TT542 shutter result](../tt542_shutter_retention/results.json)

```bash
taskset -c 3 python -m scripts.experimental.tt541_half_frame_retention play --core 3
python -m scripts.experimental.tt541_half_frame_retention report
python -m scripts.experimental.tt541_half_frame_retention_compare
taskset -c 3 python -m scripts.experimental.tt541_half_frame_witness --core 3
```
