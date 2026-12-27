# CL1868 · Steering a return by tilting the blade

[Protocol](PROTOCOL.md) · [Paired grades](results.json) · [Native records](trials.json.gz) · [Tests](../../tests/test_return_opportunity.py) · [Checksums](files.sha256)

**Keep the original movement.** Each fixed tilt lost more returns than it saved. Even choosing the best of four coordinated tilts after seeing the outcomes recovered only one of 48 losses. Neither that save nor any wrist-only save met the durability requirement. Stop before fitting a selector.

![Original losses saved and prior wins displaced](steering.png)

## Where the movement had authority

[Post-screen diagnosis](diagnosis.json) · [Code](../../scripts/continual/return_opportunity_diagnosis.py)

On the 168 original wins with active probes, all 672 coordinated alternatives made contact. The measured blade normal changed in the requested direction all 672 times and the outgoing velocity component followed on 661. On the 16 active failed touches the same movement lost contact on 14 of 64 attempts. On the 50 remaining pairs the normal changed as requested every time, yet the velocity followed on only 26. Wrist only gave 665/672 and 24/59 respectively. These counts reuse each incoming shot across directions.

Across all 20 original failed touches, 18 contacts lay in the outer 6 mm of the 76 mm blade radius vs 8 of 180 legal returns. Median radius 75.1 vs 34.0 mm. Fifteen balls left with nonpositive forward speed, and no coordinated tilt sent any of those forward. Wrist alone sent three forward. Among the 28 complete misses two acquired a touch but none became legal. These are evaluator observations. The association suggests checking whether a movement changes actual contact radius before trying to steer a departure from the rim.

All eight alternatives changed 210 rounded tapes each. Median first differing write was the third or fourth, median peak measured separation 38–82 counts by variant. Median blade center shift at the native approach was 16–17 mm on coordinated vertical tilts and 6–7 mm on horizontal ones. The two poses may be at different times. Center protection was approximate and did not outperform wrist alone.

## Rounded results

| Direction | Legal | Gains / losses | Net excluding best game | Stable | First of 48 | First five of 156 | RMS speed | Rapid turns | Jerk / speed |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| Original | 180 | — | — | 166 | 40 | 120 | 1.283 | 176 | 580 |
| Arm up | 165 | 0 / 15 | −15 | 149 | 36 | 108 | 1.341 | 212 | 571 |
| Arm down | 174 | 0 / 6 | −6 | 159 | 40 | 117 | 1.218 | 121 | 560 |
| Arm right | 173 | 0 / 7 | −7 | 159 | 38 | 114 | 1.280 | 140 | 571 |
| Arm left | 174 | 1 / 7 | −7 | 158 | 39 | 117 | 1.287 | 182 | 586 |
| Wrist up | 174 | 2 / 8 | −7 | 150 | 35 | 116 | 1.301 | 225 | 580 |
| Wrist down | 178 | 1 / 3 | −2 | 165 | 40 | 118 | 1.260 | 132 | 544 |
| Wrist right | 176 | 0 / 4 | −4 | 162 | 39 | 116 | 1.283 | 163 | 573 |
| Wrist left | 176 | 1 / 5 | −5 | 159 | 40 | 117 | 1.285 | 178 | 585 |

Motion uses all five measured axes at 60 Hz on the shortest shared interval per offer capped at 46 reads, excluding later recovery. Speed in rad/s and jerk per speed in s⁻². Rapid means another reversal within three reads with adjacent steps above .001 rad or .001 issued units. Zero rapid issued turns in every comparison. Per-axis counts and issued motion in the paired grades.

The only arm rescue was CL914 game 7 leg 4. Neither wrist rescue on CL914 survived both height shifts. Two on CL1102 did. Wrist up on 17/2 won 8/9 rounded and 8/9 continuous vs original 4/9 and 3/9. Wrist down on 22/3 won 9/9 at both vs 8/9 and 9/9. The original was already legal without rounding. Zero durable rescues vs the required three across both panels.

## Question and movement

[CL1859](../cl1859_stroke_update/README.md) tried moving the blade toward the incoming ball. Some failed replies already made contact. Could an early change of angle rescue those departures while keeping the ball near the same part of the blade?

The [movement calculation](../../scripts/continual/return_opportunity.py) starts from the acquired [CL908](../cl908_intercept_memory/README.md) motor and its assisted optical forecast. At the cue it uses the existing [CL1837](../cl1837_after_bounce/README.md) estimate of where the incoming ball crosses the moving blade plane. It uses the public joint references and [optical body calibration](../tt1065_rotary_transfer). No change on histories with at most four inward observations or without an estimated crossing. The existing revision on short histories stays in place.

The four probes ask for a 0.060 radian change in face direction up, down, right or left. Right means increasing camera x after projecting into the plane perpendicular to the normal and the upward direction. For each probe a bounded linear solve converts this request to joint displacements. With the full arm it penalizes changes in blade center and in signed distance to the expected ball. For center derivative C, normal derivative N, unit normal n and tangential gap g, the latter derivative is gᵀN − nᵀC. The wrist comparison restricts movement to pitch and roll and omits both penalties. It tests a simpler alternative. It cannot separate the value of the extra joints from the two penalties.

A smooth rate pulse begins on the first write and ends at least five reads before the estimated crossing. The later acquired drive rates are unchanged before quantization. [CL416 rounding](../../scripts/continual/pulse_feedback.py) enforces the same position and rate bounds on a 4096-count grid starting at the first reference update. Rounding may erase a small request. The initial physical state comes from the original game.

## Evidence and limits

The [native runner](../../scripts/continual/return_opportunity_native.py) reconstructs the [CL1859 comparison](../cl1859_stroke_update/slide.json.gz). For each incoming follow-up it reissues the original continuous commands, rounded original, and each distinct rounded alternative. The saved native state and later shots never enter the movement calculation. Only fully identical rounded tapes at one state share grades. The native feedback runner and a separate tape engine must agree on award, approach, departure and landing. Original continuous grades, touches, commands and measured approach are checked against the earlier game. The rounded baseline must also reproduce its earlier measurements and all three grades.

A stable return earns the legal award at nominal ball height and at ±1 mm with identical commands. For each stable rescue of a rounded loss, six intermediate shifts complete a nine-point grid. The same movement and its original are also graded at all nine heights without rounding. A durable rescue must win all 18 checks on one direction with both original nominal attempts losing. Shifted checks are correlated stresses. The [scorer](../../scripts/continual/return_opportunity_score.py) reconstructs all branches, verifies rounded reference counts, and checks the completeness and pairing of rechecks.

The original games had a varying reactive opponent. This test reuses fixed incoming states and counts only the current reply. An alternative cannot affect later offers in this study. The per-shot union uses outcomes to ask what would be possible with perfect selection. No deployed selector, update, retention or transfer is tested. There is no claim about full-game streaks or qualification, and no hardware, sealed starts, standard player, launcher or safety changes.

## Reproduction

Use table-tennis revision `1eda8dfa5` with these additions. Verify existing outputs in the repository root. Regenerate only in a separate checkout without generated records. Timing varies.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1 MKL_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1868_return_opportunity/files.sha256
taskset -c 3 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_return_opportunity.py

# Regeneration only
taskset -c 3 .venv/bin/python -m scripts.continual.return_opportunity_native
taskset -c 3 .venv/bin/python -m scripts.continual.return_opportunity_score
taskset -c 3 .venv/bin/python -m scripts.continual.return_opportunity_diagnosis
taskset -c 3 .venv/bin/python -m scripts.continual.return_opportunity_figure
```

18 tests passed. Approximately 379 CPU seconds including 131 reserved for an interrupted first run. The inherited C++ checker requested a second worker despite OMP_NUM_THREADS, both pinned to CPU 3. Restarted before reading outcomes with OMP_THREAD_LIMIT=1 and a reduced remaining native budget of 249 s. Pilot 12 cases and 309 checks at 34.56 s. Complete single-worker native run 220.22 s including 5,985 dual checks. Scoring 15.93 s, diagnosis 1.52 s, charts 3.98 s and tests about 6 s. Excludes short inspections and checksums. Usage unknown.
