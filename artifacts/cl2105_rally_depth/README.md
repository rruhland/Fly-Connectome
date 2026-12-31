# CL2105 · Catch low central opening shots

**Keep the correction for practice only.** Two formerly lost historical openings became legal returns. On 192 fresh simulated starts all four arms made **190 first returns**. The opponent answered every one. The new reaction did not activate. There is no evidence here that either the acquired correction or its online updates reduce immediate failure probability on a new match.

## Locked transfer

The [strict synthetic roster](new-matches.json) alternated compact and lateral exposure under [CL2098](../cl2098_new_matches/README.md) and the responsive TT2260 partner. Six unavailable services were replaced in place and earned no credit. Every prefix runs until the next opponent delivery or a terminal fault. These are first openings with assisted public observations and an extra opponent camera. No complete game, median streak or hardware result is implied.

The prior, acquired, online and fully frozen arms tied in every group. Each pair of rows below splits the same starts.

| First playable openings | Attempts | Returns per arm | Immediate faults |
|---|---:|---:|---:|
| First half | 96 | 94 | 2 |
| Last half | 96 | 96 | 0 |
| Compact | 96 | 95 | 1 |
| Lateral | 96 | 95 | 1 |
| Within 15 cm of center | 118 | 116 | 2 |
| Wider | 74 | 74 | 0 |
| Cue beyond 480 ms | 8 | 7 | 1 |
| Cue at or below 480 ms | 184 | 183 | 1 |
| Rising at forecast | 60 | 60 | 0 |
| Descending at forecast | 132 | 130 | 2 |

Of 161 supported signed estimates the highest was 43.69 mm, below the locked 44 mm threshold. The inherited early wide movement activated 14 times. The online arm retained eight positive and one negative public result. Its commands matched the prior and acquired controls. Freezing all updates changed movement once, on start 180 after the first award. TT2260 used one reported fallback among 190 subsequent reply requests. The opening path does not expose all candidate selections, so its fallback frequency remains unknown.

The [native replay](clearance.json.gz) matched every joint observation, scoring event and placement. Public reissue matched the controls and retained state. Each trajectory was integrated once when commands were identical. Independent replay covered 200 service prefixes including the additional frozen trajectory and its unavailable service. No overlap in 285,604 samples at 480 Hz. Minimum sampled gap 9.92 mm. The inherited arm and both new versions had the same measured RMS speed of 1.004 rad/s and normalized jerk of 1,058 s⁻² across these prefixes. Public reissue used the recorded observations, including the requested overhead samples. The independent physics proof did not regenerate camera frames.

The [descriptive fault inventory](faults.json) was added after the lock. Both errors landed on the arm’s own half. On starts 16 and 25 the public lateral forecasts were −27 and −52 mm with opposing transverse velocities. Signed warnings were 30.4 and 19.2 mm. The contact locations lay 55 and 54 mm from the paddle center, inside the historical rim contacts. The ball left at 2.89 and 2.96 m/s forward against a median 3.90 m/s. Both vertical speeds were 3.26 m/s against a median 3.17. A future study could learn when closing speed will be insufficient on moderate central descents. Retire this roster to development.

## Historical practice

The [CL2088](../cl2088_rally_serve/README.md) confirmation traced two immediate faults to very low central contacts. The predicted height was for a plane 1.53 m from the net. The actual ball reached the blade another 19–21 cm back. On the previously published [CL2095](../cl2095_rally_continuation/README.md) starts, the new arm waited for a later observation, briefly reduced shoulder rotation, then accelerated shoulder and elbow into the closing wrist movement. Both returns earned credit and both received another legal delivery from the responsive opponent. This is practice on known failures.

| Historical start | Radius from paddle center, mm | Forward exit, m/s | Vertical exit, m/s | Contact, ms from cue | Successful heights of 17 |
|---|---:|---:|---:|---:|---:|
| 12 | 75.2 → 72.0 | 4.06 → 3.15 | .31 → 3.27 | 663 → 667 | 0 → 4 |
| 14 | 75.7 → 75.3 | 3.16 → 3.25 | −1.23 → 3.09 | 638 → 642 | 6 → 7 |

Restoring the original per-start optical memory and native court reproduced all baseline observations, commands, events and placements. Changed commands began at zero-based reads 74 and 78, with identical observations through the first change. The [independent replay](response-check.json.gz) matched every measured joint reading and physical event and found no sampled intersection at 4,553 poses. The [responsive prefixes](response.json.gz) end at the opponent’s reply or the arm’s fault.

Across five previously used rosters, 117/120 nominal wins became 119/120 with no displacement. All 105 previously stable returns survived. One wide fault remained. At fixed commands over the original 17 heights through ±2 mm, 1,944 of 2,040 became 1,949, six gained and one displaced. Both new saves failed every negative vertical perturbation. Online intensity changes of −.0027 and −.0006 on the two attempts produced identical grades to the acquired movement. The [historical cuts](historical.json.gz) use the CL2024-equipped comparator and prior motion for the 118 unchanged offers. Measured normalized jerk rose 498→512 s⁻² at .669→.666 rad/s RMS from cue through matched approach. Issued normalized jerk rose 524→597 s⁻². No rapid measured reversal in those windows.

### How the arm learned

The [signed warning fit](risk.json) uses the public cue, the first supported inward observation at or beyond y=−1.05 m and the change in the projected trajectory. The 14 inputs include an estimate of the extra vertical displacement in the next 19 cm. Ridge regression learned the signed vertical component of ball displacement along the paddle face. Simulator contact details served only as offline labels. Leaving each of five rosters out in turn gave a mean absolute error of 6.94 mm across 101 supported center openings. The held predictions on the two misses were 45.9 and 55.8 mm. Threshold and movement selection used those rosters, so these are development results.

* [First practice](practice.json.gz) tried 153 shared two-phase corrections on seven warnings and three ball heights. No nominal rescue. Some shoulder and elbow adjustments arrived while the joints were still at their lower limits.
* [Closure practice](CLOSURE.md) moved the basis functions to the late optical estimate and allowed the proximal joints to accelerate nearer contact. Of the first 236 motions, two returned the first failure and one the second. A [second generation](closure.json.gz) found one direction returning both.
* [Lateral practice](MARGIN.md) added pan and roll adjustments proportional to public transverse velocity. The [final fit](margin.json.gz) retained the two wins and moved the contacts inward. The two failed perturbations at −2 mm remained. The practice batches used 3,213, 1,216 and 1,590 grade evaluations. Repeated trials on two arrivals contribute no independent exposure.

The [deployed readout](../../scripts/continual/rally_depth105_live.py) loads only the warning coefficients and the common 17 learned velocity weights from [movement.json](movement.json). The original wide motion, ordinary motor and recovery remain available. There is no backpropagation or search during play. The [pilot plan](PILOT.md) specifies the thresholds and optional chronological updates from public awards and faults. The nominal historical wins were acquired offline. No evidence of physical transfer or safety follows from these simulations.

## Reproduce

Use the [CL1725 environment](../cl1725_preparation_effect/README.md) with earlier historical studies present. Keep the four Markdown protocols and start without generated JSON outputs in a disposable checkout. Execute each shell line separately. The original paired response and proof ran in sequence under one shell. The reported CPU adjustment accounts for the resulting shared child-time counter. Generated timing and digest values can vary. Retained runs consumed approximately 1,418.44 CPU seconds including the fault inventory, excluding setup, troubleshooting and tests. Use the summary’s `cpu_seconds` plus `faults.json`’s `cpu` field. The raw summary `cpu` counter includes child processes launched under its shell. EGL emitted cleanup warnings at interpreter shutdown after the results were written. The first historical response check compared native sequences before JSON normalization and halted. A repeat comparing canonical digests of every field passed.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -c 'from scripts.continual.rally_depth105_fit import warning; warning()'
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_teacher
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_close_fit
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_margin_fit
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_archive acquire
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_archive local
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_response respond
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_response proof
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_play seal
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_play run
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_faults
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_check
taskset -c 2 .venv/bin/python -m scripts.continual.rally_depth105_score
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_rally_depth105.py
```

[Initial protocol](PROTOCOL.md) · [Pilot](PILOT.md) · [Lock](new-matches-lock.json) · [Roster](new-matches.json) · [Summary](summary.json) · [Tests](../../tests/test_rally_depth105.py) · [Decision](decision.csv) · [Checksums](files.sha256)
