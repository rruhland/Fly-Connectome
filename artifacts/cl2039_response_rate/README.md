# CL2039 · Practicing with uncertain arm dynamics improved repeated returns

**Keep the retrained motor without the extra timing input as a simulation comparator.** On 192 paired offers under new signed response variations it reached two consecutive returns 48 times, up from 26 for CL2026. Runs of four went from 3 to 10. Yet it reversed direction more often and traveled over twice as far after commands stopped. Under the prior Desk model it lost two openings, failing the cross-body requirement. The newly measured timing channel failed its comparison and neither motor earned a claim for online learning. No physical controller change follows.

[Protocol](PROTOCOL.md) · [Fit](FIT.md) · [Second stage](PAIRED.md) · [Motor](../../scripts/continual/response_rate39.py) · [Responses](summary.json) · [Tests](../../tests/test_response_rate39.py)

## Acquisition

The [CL2026](../cl2026_pitch_echo/README.md) static readout changes three pitch rates through four nonlinear units using public ball estimates, confirmed targets and measured motion. The **conditional** version learns how a single earlier measurement of opening timing shifts each unit and its three outputs. A valid five-read activation estimates a time shift against the historical public response as in [CL2035](../cl2035_pitch_timing/README.md). Hold that estimate across future releases in the same installation. The **unconditional** version learns with this channel always at zero, leaving 16 of 48 parameters inactive. Both retain the ordinary [CL1992](../cl1992_edge_return/README.md) public history update. Neither sees a clock, simulator label or expected contact.

One simulated first offer with the original motor in each of 384 rooms gave 364 activations, 364 timing measurements and 350 guarded readings. Each room has eight future offers, two stripped of all earlier history. Both learners started from identical weights and received identical draws of 32 examples, eight without history, across 144 generations. Each generation scored 20 proposals, the current mean and original control. That is 101,376 simulated trajectories per role with reuse, including controls. Rank selection, movement costs, displacement costs and the fixed final-mean rule are in [FIT](FIT.md).

A fast screen used delayed, noisy side projections in 96 fresh rooms of six offers. Over 576 releases original / unconditional / conditional achieved 121 / 146 / 130 pairs and 36 / 35 / 29 triples. On the 192 without history the corresponding pairs were 39 / 48 / 43. Only the paired evaluation below includes the responsive two-camera observation interface during each attempt. [Screen details](screen.json)

## Paired play

Eight offers in each of 24 new rooms, keeping waits and missed attempts. A for four, B for two, restored A for two with independent camera perturbations, motion-dependent projections and missing deliveries as in [CL2031](../cl2031_pitch_field/README.md). Use each role's own earlier public experience. The same releases were evaluated under two arm assumptions. Signed uses unseen correlations of axis lags and wider gain variation built from [CL2019](../cl2019_receipt_court/README.md). Desk retains the CL1953 directional transient and settling. All roles activated on 172 of 192 offers with three late starts. Every distinct simulation, 1,598 per body, was reissued and its dense states checked.

Count consecutive powered returns from the second physical encounter through expiry. Require upward blade speed over 50 mm/s and simultaneous ball rise and signed separation from the moving face, measured along the normal after 26 mm allowance. Main entries list **openings / pairs / triples / four** at 45 mm. No role reached eight. The last two columns count pairs at 50 mm.

| Motor | Signed | Desk | Signed 50 | Desk 50 |
|---|---|---|---:|---:|
| CL1992 stock | 89 / 24 / 7 / 3 | 109 / 50 / 16 / 11 | 20 | 45 |
| CL2026 original | 89 / 26 / 6 / 3 | 111 / 50 / 21 / 12 | 22 | 49 |
| Unconditional | 99 / 48 / 16 / 10 | 109 / 53 / 25 / 12 | 40 | 50 |
| Unconditional frozen | 99 / 51 / 13 / 3 | 106 / 50 / 20 / 10 | 41 | 48 |
| Conditional | 100 / 45 / 12 / 5 | 110 / 47 / 17 / 6 | 39 | 43 |
| Conditional frozen | 93 / 42 / 13 / 6 | 100 / 45 / 23 / 13 | 29 | 42 |
| Conditional, zero timing | 101 / 42 / 12 / 8 | 112 / 50 / 20 / 12 | 35 | 48 |
| Conditional, reversed timing | 100 / 43 / 10 / 7 | 109 / 51 / 23 / 11 | 29 | 48 |
| Conditional, only timing retained | 92 / 43 / 13 / 7 | 97 / 34 / 7 / 5 | 33 | 31 |

* **Prior practice.** Against original, unconditional gained 25 signed pairs and displaced 3. Removing the strongest room left +18. Desk gained 12 and displaced 9, leaving +1 after deletion. On the 24 first offers alone, signed pairs went 3 → 8 and Desk 5 → 9. On offers 2–8 these were 23 → 40 and 45 → 44. On the two B offers signed pairs stayed 6 and Desk fell 10 → 8. After restoring A the corresponding changes were 7 → 13 and 13 → 13. Signed gains concentrated in the lively and nonlinear groups, 14 → 24 and 10 → 19. Dissipative improved 2 → 5. The weak group yielded no pairs in either panel.
* **Online contribution.** Frozen roles keep the learned motor and within-attempt feedback while holding history at its initial value. Allowing the ordinary updates in unconditional gave 51 → 48 pairs on signed and 50 → 53 on Desk. Four-runs improved on both. Conditional vs frozen gained three signed pairs and two Desk pairs, but the Desk effect disappeared after deleting the strongest room. With ordinary updates kept, using timing changed 145 signed trajectories relative to zero. Rounded feedback differed before the baseline second encounter on 126. Pair counts improved 42 → 45 there but fell 50 → 47 on Desk and trailed the separately acquired unconditional motor on both bodies.
* **What moved.** In signed room 0 on offer one the first three pitch references at read four were [−4, 4, 4] unconditional vs [4, 4, 4] original. At read six the rounded joints were [0, 1, 2] vs [2, 1, 2]. Neither scored there. In 169 releases the rounded motion had already changed before the original second encounter. Across 170 shared in-window second encounters, mean blade lift rose from 184 to 214 mm/s, contact time shifted from 440 to 439 ms and simultaneous height rose 51.4 → 56.2 mm. Counting absolute rise alone at 45 mm would give 50 → 62 signed pairs and 62 → 59 Desk pairs.
* **Motion cost.** On signed, unconditional vs original gave 5.08 vs 3.05 rapid turns/s, jerk per speed 376 vs 375 per second squared and path in the 500 ms held interval 9.39 vs 4.09 counts. On Desk these were 7.73 vs 6.99, 482 vs 517 and 14.98 vs 7.81. Among 119 signed first-15-read windows matched within 10% measured speed, turns still rose from 7.29 to 9.08/s. On 142 matched Desk windows turns fell from 11.07 to 10.18/s. Neither measure establishes comfort or safety. The next test should reward controlled stopping and penalize short opposing turns during practice.

[Summary](summary.json) stores total powered returns followed by counts through 1, 2, 3, 4, 8. Power and strict are absolute rise at 45 and 50 mm. Combined and combined50 include separation. Motion vectors list RMS angular speed, RMS jerk, jerk per speed and rapid turns per second. These two body assumptions use the same offers. This is a development simulation of projected marks, without real images, hands or physical qualification.

## Cost and reproduction

Batching six candidate motors with 64 releases each in one court took .214 CPU seconds vs .487 for six separate calls and gave identical scores. [Practice](../../scripts/continual/response_rate39_practice.py) stores running maxima over all 22 substeps per read. Full tapes independently reproduced all 128 pilot trajectories and the dense grade agreed at both thresholds. Total pilot, bank generation, fitting, screening, paired simulation and verification took 375.986 CPU seconds, excluding compiler subprocesses, reports, tests and inspection. Nine tests passed.

Run from the repository root with CL2031 dependencies. Existing results are verified. In a separate copy with generated outputs absent, append `--record` to each research command except the pilot practice check. The screen supports `--review` to regrade its saved scores. The paired module supports `--body test` or `--body desk`.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_bank pilot
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_practice
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_bank practice
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_fit
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_bank screen
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_screen
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_live
taskset -c 2 .venv/bin/python -m scripts.continual.response_rate39_report
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_response_rate39.py
sha256sum -c artifacts/cl2039_response_rate/files.sha256
```
