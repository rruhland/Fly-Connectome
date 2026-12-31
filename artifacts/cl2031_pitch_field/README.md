# CL2031 · Does a new readout make the learned movement more useful?

**Keep CL1992 as a comparison.** On the nominal [CL2019](../cl2019_receipt_court/README.md) fitted arm, the [CL2026](../cl2026_pitch_echo/README.md) nonrecurrent correction gained three pairs with simultaneous rise and clearance but lost two net openings. Measured jerk per speed increased 11%. Updating between offers added two pairs over frozen, with no gain for earlier or later positive response. Both [transfer and adaptation tests](PROTOCOL.md) failed.

A [follow-up](FOLLOWUP.md) isolated the information in the first positive movement. Five public feedback samples gave a timing correction that reduced subsequent position error from 1.15 to .33 counts on these modeled arms. It also reduced error from 1.86 to 1.00 on the other Desk model. This is a prediction result. The motors scored here never received that correction.

[Campaign](../../scripts/continual/pitch_field_run.py) · [Summary](summary.json) · [One update](once.json) · [Timing](timing.json) · [Repeated commands](repeat.json) · [Tests](../../tests/test_pitch_field.py)

## Paired development offers

Sixteen independent simulated installations had eight offers each. Use stationary starts on a camera A for four offers, a shifted and noisier B for two, then restore A for two. Each phase gets new releases. Compare on the same 128 offers under four arm assumptions. The three CL2019 fits are identical on the earlier Desk withdrawals and differ by one control read in the uncertain positive opening. Desk uses the original CL1953 dynamics with CL1939 directional response variation and its own settling. These are four matched assumptions over the same offers. All 128 offers count in each comparison. Each arm activated on 118, five of them late. The projected paired observations vary in lens, placement, age, phase, missed exposures and cadence jitter, with CL1954 enlarged side marks during descent. There are no real images, hand, hardware or physical release tests here.

An opening is the first qualifying hit starting at encounter two. Require upward local face speed above 50 mm/s and both rise and separation of 45 mm at a common simulation sample before expiry. Separation projects ball minus moving blade center on the instantaneous normal and subtracts 26 mm. Count consecutive powers and stop at any break. Entries show **openings / pairs / triples**. Each readout receives the same CL1992 side feedback and CL1981 curve prior. Online updates use only the player's own supported public readings. Frozen suppresses changes between offers. Wrong assigns another room's completed eligible public evidence in rotation, after the current step. Its own responsive movements can affect availability.

| Arm | Stock online | Static online | Static frozen | Static wrong | Static online at 50 mm |
|---|---|---|---|---|---|
| Nominal | 61 / 24 / 17 | 59 / 27 / 19 | 62 / 25 / 15 | 60 / 18 / 7 | 57 / 24 / 17 |
| Earlier | 51 / 21 / 13 | 55 / 24 / 15 | 55 / 24 / 15 | 55 / 13 / 7 | 46 / 21 / 13 |
| Later | 62 / 29 / 17 | 64 / 29 / 19 | 63 / 29 / 20 | 64 / 16 / 4 | 58 / 25 / 19 |
| Desk | 68 / 36 / 20 | 67 / 39 / 20 | 62 / 32 / 16 | 63 / 26 / 6 | 65 / 35 / 18 |

* The nominal static gain came from two installations, with one pair left after deleting the strongest. Four openings gained across the earlier model but the later one lost four runs through four. At 50 mm nominal gained two pairs and neither remained after deleting the strongest room. Static online medians were 0, 0, .5 and 1. Respectively 8, 2, 10 and 5 offers reached four. None reached eight. None of the weak setups made a pair.
* Conventional rise alone gave nominal static 156 powers with 91 / 33 / 20 vs stock 148 with 88 / 33 / 17. Simultaneous clearance reduced totals to 116 and 111. Frozen static had 106 at the joint criterion. Stock frozen had 114, and both frozen readouts made 25 pairs.
* Across first, familiar 2–4, moved 5, next 6 and restored 7–8, nominal static pairs were 4, 8, 3, 3, 9 vs frozen 4, 10, 2, 3, 6 and stock online 4, 8, 2, 3, 7. These releases differ, so only the simultaneous matched differences isolate a policy change. Updating changed 102 nominal static commands at the offer level vs frozen, including 101 first differences before the frozen trajectory's second encounter. All 102 also changed rounded measured pitch motion. The static vs stock online comparison changed all 118 active trajectories, typically a read after engagement.
* Nominal static vs stock online had five-axis measured RMS speed .141 vs .151 rad/s, jerk per speed 399 vs 359 per second squared, rapid turns 3.42 vs 3.53 per second and path in the following held 500 ms of 3.71 vs 4.12 counts. On the first 15 active reads with measured speeds matched within 10%, jerk per speed was 396 vs 380 on 95 offers. The online vs frozen static comparison on 87 speed-matched early movements gave 412 vs 431. The [summary](summary.json) includes issued motion, axis travel during hold and gained and lost outcomes. Each distinct command tape was independently reissued on its simulated arm, checking every dense sample and the contact list. The earlier CL1958 bounds remain. No smoothness certification follows from these sampled movements.

## Which updates helped?

[Reissue](../../scripts/continual/pitch_field_once.py) on the same development offers after seeing the comparison. Start every method identically, keep its first accepted lesson and then either freeze both estimates, continue the optical normal equations alone, continue the body lag statistics alone or update both. Confidence tracks the retained information. Entries are simultaneous 45 mm pairs.

| Body | Static once | Then optical | Then body | Then both | Stock once | Stock online |
|---|---:|---:|---:|---:|---:|---:|
| Nominal | 24 | 26 | 24 | 27 | 25 | 24 |
| Earlier | 22 | 24 | 22 | 24 | 20 | 21 |
| Later | 28 | 28 | 29 | 29 | 29 | 29 |
| Desk | 39 | 37 | 39 | 39 | 35 | 36 |

Static continuing both after one update gained 3, 2 and 1 pairs without losing a pair on the three chronological variants. This is a more favorable contrast than learning vs frozen acquisition, since the first update by itself **reduced** pairs on all three. On Desk the first update gave seven more pairs than frozen. Subsequent updates gained two and lost two. The nominal and earlier gains arose mostly with continued optical measurements, the later one with body response. A single timing estimate cannot explain all gains.

## An observation the old memory largely missed

The [timing diagnostic](../../scripts/continual/pitch_field_timing.py) starts from a historical public step fit for positive and negative targets. For each axis only the positive increments before the first decrease contribute a time derivative. Use a centered finite difference of the step response. Sum the derivatives weighted by the already issued increments. Fit one shared multiplier by least squares against five rounded encoder displacements following the first positive step on the first activation. Clip to ±1 read. Keep the estimate fixed. On later releases forecast the same five samples from the confirmed reference sequence, without feeding back later measured positions. Positive shifts mean earlier response.

All 16 installations per body yielded an estimate. For the nominal, earlier and later cases the mean shifts were −.022, +.966 and −1 reads. The existing public lag score averaged −.443, −.514 and −.579 among 16, 14 and 15 available first readings. It mixes opening and reversal evidence. The new forecast uses no arm labels or ball measurements. Its nominal prior also underlies three simulations, so a matching shift is an intentionally favorable test of identifiability.

| Body | Eligible later offers | Nominal MAE | Adjusted | Reversed | ±1 count fit noise |
|---|---:|---:|---:|---:|---:|
| Nominal | 102 | .249 | .246 | .255 | .268 |
| Earlier | 102 | 1.361 | .340 | 2.694 | .348 |
| Later | 102 | 1.848 | .396 | 3.422 | .396 |
| Desk | 102 | 1.863 | 1.002 | 3.003 | 1.013 |

Over all three chronological variants the first eligible later release improved from 1.191 to .322 counts and all later activations from 1.153 to .327, with .782 gain after removing the most favorable room across all three. In an [additional check](../../scripts/continual/pitch_field_repeat.py), 303 of 306 later five-command sequences differed from the fitting sequence. On 100 changed Desk sequences the error was 1.836 vs 1.000 adjusted or 1.716 reusing the measured positions directly. The remaining two Desk sequences were identical. Predictions alone cannot establish what a modified controller would do. Test the isolated opening adjustment on separate paired movements.

## Reproduction

Use the CL1725 environment from the project root. Every command below verifies existing outputs. In a clean copy retaining both protocols, append `--record` to each research module to produce missing outputs. To review saved one-update records without simulating use `pitch_field_once --review`. Input hashes cover the earlier fits and runtime sources.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_field_run
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_field_report
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_field_once
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_field_timing
taskset -c 2 .venv/bin/python -m scripts.continual.pitch_field_repeat
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_pitch_field.py
sha256sum -c artifacts/cl2031_pitch_field/files.sha256
```

13 tests passed. Main simulation CPU 155.231 s, follow-up arms 74.782 s and timing analyses 1.969 s. Excludes compiler subprocesses, report formatting, inspection and tests.
