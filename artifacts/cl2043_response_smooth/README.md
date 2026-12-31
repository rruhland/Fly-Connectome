# CL2043 · A learned response to repeated images slowed the arm before expiry

**The motor learned to slow down while it still had commands available.** On the signed arm it reduced travel over the next half second from 8.88 to 4.01 encoder counts. Even on trials matched for early speed, contact timing and expiry read, travel fell from 9.51 to 3.84 counts. However, it lost six successful openings, four pairs and three triples. Retain this as a simulation experiment. It fails the required preservation of powered play.

[Protocol](PROTOCOL.md) · [Search](FIT.md) · [Motion check](MOTION.md) · [Exploratory analysis](RECOVERY.md) · [Motor](../../scripts/continual/response_smooth43.py) · [Summary](summary.json) · [Tests](../../tests/test_response_smooth43.py)

## Learned feedback

Start from the [CL2039 unconditional motor](../cl2039_response_rate/README.md), which gained signed pairs at the cost of motion. The learned addition has two parts.

* A second direct pitch-rate proposal uses the last accepted rate, measured joint change and reference error at each joint. On a repeated old optical cue each axis mixes the two proposals according to public gap, speed, joint lag and a decaying trace of missing optical updates. Fresh observations reset the trace.
* A smaller learned correction adjusts the original pitch rates using the same joint measurements. It remains available on fresh cues.

Full uses both parts. Repeated and adjusted retain the first and second parts respectively. All terms are computed before lateral steering and integer limits. Receipt handling, optical engagement and expiry remain unchanged. No new commands after expiry. In frozen controls each release starts with the same long-term estimates, keeping within-attempt feedback. Other roles update their CL1992 estimates from their own earlier public observations.

## Practice and transfer

Practice alternated the CL2039 signed training range and CL1953 Desk on common offers. For each body a simulated CL2026 episode supplied a possible first reading in 192 setups. Each had eight future examples including two with all history dropped. The optimizer evaluated 168 generations of 20 proposals, one baseline and one mean over matching 32-example batches, 118,272 trajectories with reuse. It charged for rapid turns and measured travel while the reference stayed fixed for 500 ms. A preliminary pilot bank was discarded before scoring because reusing a mutable player would have linked the setups. Every retained setup had an independent player.

The [fast screen](screen.json) used noisy delayed side projections with 12% independent missed samples. On 512 future releases scored under both assumptions, pairs fell from 243 to 230, triples rose from 50 to 55, and four-runs rose from 15 to 19. Held travel dropped from 12.72 to 7.26 counts and turns from 6.48 to 5.77/s. Signed pairs alone fell 125 → 110 and Desk rose 118 → 120. Both full and repeated cleared the pooled screen. The fast camera's independent losses are an approximation.

The paired check used 24 new setups, eight offers each. Four A, two B, two restored A under shifted responsive cameras as in [CL2031](../cl2031_pitch_field/README.md). Signed uses the unseen axis correlations of CL2039. Desk retains the prior model's directional transient and settling. The two body assumptions reuse the same 192 launches and camera schedules. Every offer counts, including 15 waits and one late start per body. Each distinct tape was reissued and checked against all 22 physical samples per read. Stock and unconditional proposals were independently replayed on their actual public observations.

Count powered openings / pairs / triples / four at 45 mm. Each consecutive return from the second physical encounter must have upward blade speed over 50 mm/s and simultaneous ball rise and signed clearance from the moving blade. The last columns count pairs at 50 mm.

| Motor | Signed | Desk | Signed 50 | Desk 50 |
|---|---|---|---:|---:|
| Stock CL1992 | 83 / 30 / 5 / 1 | 93 / 41 / 13 / 6 | 23 | 39 |
| CL2039 unconditional | 100 / 44 / 11 / 0 | 110 / 55 / 8 / 4 | 37 | 50 |
| Unconditional frozen | 100 / 40 / 12 / 0 | 102 / 44 / 10 / 6 | 34 | 35 |
| Full | 94 / 40 / 8 / 0 | 106 / 53 / 12 / 4 | 33 | 45 |
| Full frozen | 95 / 43 / 7 / 0 | 103 / 47 / 11 / 6 | 36 | 40 |
| Repeated | 96 / 39 / 11 / 0 | 108 / 48 / 12 / 6 | 31 | 42 |
| Repeated frozen | 92 / 42 / 10 / 0 | 103 / 45 / 11 / 5 | 35 | 38 |
| Adjusted | 98 / 43 / 12 / 1 | 109 / 55 / 11 / 5 | 36 | 50 |

* Full passes all Desk criteria. It fails signed openings and triples. Repeated fails pair retention at both heights on both bodies. No role reached eight or produced pairs with the weak contact model. Without the simultaneous separation requirement, 45 mm unconditional → full pairs would be 59 → 50 signed and 70 → 66 Desk.
* Full gained one signed pair and lost five, gained two Desk pairs and lost four. Against stock it retained ten extra signed pairs, six after deleting the strongest room. On first offers unconditional → full pairs were 7 → 7 signed and 6 → 5 Desk. Later pairs were 37 → 33 and 49 → 48. With B cameras pairs were 12 → 10 and 12 → 13. Restored A gave 8 → 7 and 17 → 16.
* CL2039 unconditional alone met the online contrast here. Updating earlier evidence vs frozen gained seven and displaced three signed pairs, gained eleven and displaced zero on Desk. Removing the best installation left +2 and +8. Openings were flat and +8. Both bodies lost triples. In CL2039 itself signed pairs fell 51 → 48 with updates, so the effect depends on the cohort. Full online changes were −3 signed and +6 Desk.

## Why travel fell

Over 175 common in-window second contacts on each arm, signed blade lift fell 223 → 221 mm/s while mean contact time stayed near 433 ms. Desk fell 242 → 239 mm/s with timing near 436 ms. Changes reached rounded feedback before the baseline second encounter on 139 signed and 129 Desk releases. The full motor often began adjusting well before expiry.

| Unconditional → full | Signed | Desk |
|---|---|---|
| Rapid turns/s, all trials | 4.72 → 3.72 | 7.58 → 6.60 |
| Jerk per speed, per second squared | 381 → 372 | 520 → 536 |
| Held path, encoder counts | 8.88 → 4.01 | 13.30 → 6.57 |
| Turns/s, matched speed over first 15 reads | 8.65 → 7.64 (168) | 10.90 → 10.59 (173) |
| Held path, also matched contact time and expiry | 9.51 → 3.84 (95) | 12.54 → 6.03 (99) |
| Last issued step on optical expiry | 3.38 → 1.32 | 3.66 → 1.12 |
| First measured step after optical expiry | 2.33 → .86 | 3.03 → 1.36 |
| 95th percentile of held path on expiry | 23.97 → 9.41 | 31.92 → 17.64 |

Full ended earlier on 48 signed and 50 Desk attempts and later on 27 and 25. Among trials matched for early speed within 10%, second contact time within 1/60 s and identical expiry read, signed turns still fell 4.55 → 3.48/s and Desk 7.13 → 6.08/s. Those are descriptive subsets. The repeated branch explains most of the travel change. Adjusting the original rate feedback alone left held path at 8.17 and 11.85 counts. The stock values were 2.79 and 5.76, so substantial motion remains.

In the exploratory frozen comparison, 164 of the 177 first differences on each body happened when the unmodified trajectory saw just one old cue and got fresh evidence on its next read. Nine followed longer recoverable gaps and three were terminal. One command changed when a fresh cue had already returned after an earlier miss, consistent with the steering coordinates recording the accepted component of the same integer step differently. The one-gap group gained three and displaced one signed pair, gained five and displaced four Desk pairs. This grouping does not by itself identify the cause of the full motor's losses. A useful follow-up is to practice with the measured distribution of optical gaps and test whether waiting another update protects live play.

[Summary](summary.json) contains powers and runs through 1, 2, 3, 4 and 8. Combined includes blade separation, power uses absolute rise, combined50 and strict use 50 mm. Motion vectors list RMS angular speed, RMS jerk, jerk per speed and rapid turns/s. These are projected marks, without raw images, hands, physical qualification or hardware changes.

## Reproduction

Run at the repository root with the CL2039 dependencies. Existing files are verified. To regenerate in a separate copy with generated CL2043 results absent, add `--record` to each research module except the practice verifier. The screen also supports `--review`, and the paired evaluator supports `--body test` or `--body desk`.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_bank pilot
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_bank practice
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_bank screen
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_practice
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_fit
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_screen
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_live
taskset -c 2 .venv/bin/python -m scripts.continual.response_smooth43_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_response_smooth43.py
sha256sum -c artifacts/cl2043_response_smooth/files.sha256
```

Fourteen tests passed. The pilot, banks, acquisition, screen and paired verification took 351.392 parent-process CPU seconds, including 1.961 for the discarded pilot, excluding compiler subprocesses, reports, tests and inspection.
