# CL2050 · Practice with measured optical timing and wait through an isolated frame gap

**The camera model reproduced missing updates more accurately. The new readout still missed its movement and return targets.** Delaying feedback until the second repeated image cut post-command travel by about half. Rapid turns fell less than required on both arm models, and signed triples fell 25 → 21. Keep this an offline result.

[Protocol](PROTOCOL.md) · [Sensor model](SENSOR.md) · [Paired lock](PAIRED.md) · [Fit](../../scripts/continual/response_expiry50_fit.py) · [Actor](../../scripts/continual/response_expiry50_live.py) · [Tests](../../tests/test_response_expiry50.py)

## Can the learner practice the observed gaps?

[CL2043](../cl2043_response_smooth/README.md) learned to slow the arm through stale images, cutting post-command travel by half but losing some powered runs. Practice used 12% independent missing observations. Subsequent analysis found that many first missed updates were isolated, followed by immediate recovery.

Reissue the completed CL2043 unconditional simulations. Their 384 trajectories reproduced every earlier command, activation and repeated cue. The resulting [cue records](cues.npy) contain only enabled and fresh flags, public host time, last cue's age, optical interval, height, speed and side offset. There is one record per actuator read in each of two bodies × 24 setups × eight offers × 60 reads. All values are zero when disabled. Fit the distribution of next accepted updates using 16 setups, reserving eight for checking timing. The neighbors depend on the previous image's host age and whether the ball is approaching, returning or near the face. The [simulated camera](../../scripts/continual/response_expiry50_view.py) projects the **current** trajectory at sampled delay. It adds a nominal 40–60 ms exposure lag to the observed host age. A training draw never supplies a target position or action.

Among 3,785 reserved transitions from an active read, 69.35% supplied a new cue. The [model](prediction.json) forecast 68.39%. Mean squared probability error was .123 vs .247 for a constant .88. In an exploratory comparison, using the training mean gave .213 and host age alone gave .129. Interval prediction error fell from 6.93 to 3.16 ms among 2,625 fresh transitions. This is evidence about the camera model, independent of success at play.

| Check inside active windows | Reserved paired histories | Independent proxy | Empirical proxy |
|---|---:|---:|---:|
| Fresh fraction after activation | .717 | .795 | .694 |
| Mean accepted interval, ms | 40.26 | 37.58 | 39.73 |
| Final consecutive repeated reads | 3.89 | 2.97 | 3.83 |
| Single repeat before a fresh cue | 494 / 2,625 | 2,252 / 23,206 | 2,936 / 15,883 |

The [window check](refresh.json) excludes the transition out of active control. Simulated proxies use the unconditional motor on separate screen offers. Longer recoverable gaps remain underrepresented in the empirical model, 65 in 15,883 vs 31 in 2,625. The faster simulation estimates missingness from observed timing and projected position. It does not perform the full paired observation test.

## Separating the sensor and strategy

Use the same CL2039 unconditional starting motor and CL2043 optimization, loss, population, launch draws, dropout of earlier history and initial parameter values. Each fit scored 168 generations × 32 examples × 22 candidates including controls. Reuse the completed independent fit, and fit the empirical motor with only the active optical simulation changed. All 21,968 observations through the activation read matched across the two fast sensors. Both acquired readouts use earlier CL1992 evidence, confirmed pitch targets and measured movement. The learned second rate can contribute only on an old optical cue.

* **Immediate** applies learned feedback on the first repeated cue.
* **Deferred** gives the same second proposal zero weight on an isolated repeat, keeping the optical memory and ordinary acquired rate adjustment. A second consecutive repeat permits the learned response. Activation, rate bounds, receipts and expiry stay unchanged.

Use the same 512 future offers on both arm models. The table shows pooled simultaneous pairs / triples at 45 mm in the [fast screen](screen.json). The last columns use the empirical camera.

| Motor | Independent camera | Empirical camera | Held path, counts | Rapid turns/s |
|---|---|---|---:|---:|
| CL2039 unconditional | 243 / 50 | 163 / 36 | 17.28 | 5.35 |
| Independent fit, immediate | 230 / 55 | 151 / 29 | 9.07 | 4.51 |
| Independent fit, deferred | 238 / 56 | 167 / 36 | 10.48 | 4.97 |
| Empirical fit, immediate | 226 / 54 | 157 / 36 | 7.47 | 4.55 |
| Empirical fit, deferred | 230 / 50 | 169 / 40 | 9.13 | 4.86 |

The empirical fit with deferral cleared the paired testing threshold under empirical optics, as did the independent fit with deferral and the immediate empirical fit. Camera model choice changes which fit looks best.

## Paired simulation

On 24 new installations each arm assumption received the same eight drops per setup as in [CL2031](../cl2031_pitch_field/README.md), with new launches, paired camera projections, four offers on A, two on B and two restored to A. Signed is the held-out family of response shifts and correlations in [CL2039](../cl2039_response_rate/README.md). Desk uses the prior CL1953 arm dynamics with settling. Each variant received only its own earlier observations and acknowledged references. Frozen variants keep the initial long-term estimates and use ordinary feedback within each release.

Every row includes 192 offers per arm, 173 activations and two late starts. Every distinct simulated tape, 1,647 per arm, reproduced all dense states. Stock, unconditional and immediate CL2043 reproduced the prior public proposals. Table entries are opening / pair / triple / four consecutive powers at 45 mm. Upward blade speed must exceed 50 mm/s. Ball rise and signed normal gap from the moving blade must clear the height at the same simulation sample before loss, expiry or next contact. Start counting with the second physical encounter. Last two columns count pairs at 50 mm. No role reached eight.

| Motor | Signed | Desk | Signed 50 | Desk 50 |
|---|---|---|---:|---:|
| Stock CL1992 | 93 / 42 / 17 / 11 | 98 / 56 / 23 / 11 | 41 | 48 |
| CL2039 unconditional | 99 / 41 / 25 / 13 | 98 / 41 / 16 / 8 | 39 | 38 |
| CL2039 unconditional frozen | 98 / 42 / 23 / 13 | 97 / 43 / 17 / 7 | 40 | 42 |
| Independent, immediate | 97 / 40 / 25 / 11 | 98 / 40 / 17 / 7 | 38 | 37 |
| Independent, deferred | 99 / 42 / 27 / 12 | 100 / 40 / 16 / 8 | 40 | 36 |
| Empirical, immediate | 97 / 42 / 22 / 7 | 96 / 39 / 17 / 8 | 40 | 38 |
| Empirical, immediate frozen | 98 / 42 / 19 / 9 | 96 / 39 / 15 / 7 | 40 | 37 |
| Empirical, deferred | 99 / 42 / 21 / 11 | 96 / 38 / 17 / 7 | 41 | 37 |
| Empirical, deferred frozen | 98 / 42 / 21 / 11 | 96 / 38 / 16 / 6 | 41 | 38 |

* The primary empirical deferred motor vs unconditional gained two signed pairs and displaced one. Removing its best installation left −1. On Desk it gained one and lost four. The two had five first-offer pairs on each body, then 36 → 37 signed and 36 → 33 Desk. With moved cameras signed pairs stayed at 12 and Desk fell 13 → 11. Restored A gave ten either way on signed and six either way on Desk. Absolute rise alone gave 55 → 56 signed pairs and 54 → 53 Desk pairs.
* **Timing strategy.** Deferring the empirical fit kept signed pairs at 42 and reduced Desk pairs 39 → 38. Deferring the independent fit increased signed pairs 40 → 42 and kept Desk at 40. With deferral held fixed, changing the training sensor kept signed pairs at 42 but reduced triples 27 → 21. Desk fell 40 → 38 pairs. Neither effect passes the locked attribution tests. Online updates left empirical pair counts unchanged on both assumptions.
* **Motion.** Unconditional → empirical deferred rapid turns fell 5.09 → 4.79/s signed and 6.88 → 6.37/s Desk, short of the required 10%. Held path in 500 ms fell 11.37 → 5.14 and 13.53 → 7.06 counts. Among 114 signed and 108 Desk attempts with measured first-15-read speed within 10%, second contact time within 1/60 second and identical expiry read, paths still fell 13.03 → 5.75 and 14.24 → 6.80. Final command on expiry fell 4.40 → .54 signed and 4.24 → .91 Desk. Rounded feedback already changed before the second encounter in 116 signed and 124 Desk releases.
* The **original immediate CL2043** alone met both bodies' retention and motion criteria here. Turns fell to 4.30 and 6.15/s, held paths to 4.29 and 6.17 counts. This is a comparison against unconditional. Stock made 16 more Desk pairs here. The original immediate readout also missed its signed opening and triple requirements on its own earlier cohort.

[Summary](summary.json) reports totals followed by counts reaching 1, 2, 3, 4 and 8. Combined includes moving clearance at 45 mm, power uses only rise, combined50 and strict use 50 mm. Motion vectors list RMS speed, RMS jerk, jerk per speed and rapid turns per second. These are development projections, without a releasing hand, raw images or physical validation.

## Descriptive sensitivity across earlier cohorts

This [additional comparison](pooled.json) was added after the first signed result. It preserves each locked decision separately. Use 72 simulated installations from CL2039, CL2043 and CL2050 for the common motors, 576 offers per arm assumption. Pair changes use the same launches. The two assumptions reuse the same releases.

* Stock → CL2039 unconditional on signed yielded 96 → 133 pairs, 29 → 52 triples and 15 → 23 fours. Pairs changed by +24, +14, −1 over the three cohorts. Removing the strongest cohort left +13. Desk yielded 147 → 149 pairs, 52 → 49 triples and 28 → 24 fours. Pair changes were +3, +14, −15. Removing the strongest cohort left −12.
* Updating CL2039 unconditional vs frozen gave 133 → 133 signed pairs with 12 gained and 12 lost. Desk gave 137 → 149 with 21 gained and nine lost. Removing the strongest Desk cohort left one additional pair.
* Immediate CL2043 vs unconditional over the last two cohorts reduced signed pairs 85 → 80 and Desk 96 → 93. Rapid turns fell 4.90 → 4.01 and 7.23 → 6.38/s, held paths 10.12 → 4.15 and 13.41 → 6.37 counts. The repeated motion reduction merits further study. No controller change follows.

## Reproduction

Run from the repository root with the CL2043 dependencies. Existing outputs are checked. To regenerate in a separate copy with generated CL2050 results absent, append `--record` to research modules **except** prefix and practice. Use `--review` on screen for saved fast grades. The paired evaluator permits `--body test` or `--body desk`.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_evidence
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_sensor
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_prefix
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_practice
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_fit
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_screen
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_check
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_live
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_report
taskset -c 2 .venv/bin/python -m scripts.continual.response_expiry50_pool
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_response_expiry50.py
sha256sum -c artifacts/cl2050_response_expiry/files.sha256
```

Fourteen tests passed. Evidence replay, pilot, prefix, fit, screening, paired simulation and reissue took 367.275 parent-process CPU seconds, excluding compiler subprocesses, reports, calibration summaries, inspection and tests.
