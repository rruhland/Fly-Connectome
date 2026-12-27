# CL1899 · Can the learner anticipate a costly reversal?

**27 December 2026 · Keep the current player.** A prior learned from public camera arcs reduced mean rise error by about 1.2–1.4 mm against a fixed physics estimate on the varied and re-aimed simulations. The advantage disappeared when omitting one history on each panel. At the higher release with the camera aim check, both estimates earned 17 powered lifts vs 15 unchanged. Learning reached six pairs instead of five but displaced an opening. Measured rapid turns rose from 15 to 31. Halving the learned correction preserved the opening and gave four pairs, matched by a constant half correction.

[Protocol](PROTOCOL.md) · [Estimator](../../scripts/continual/reversal_margin.py) · [Replay](../../scripts/continual/reversal_margin_replay.py) · [Measurements](results.json.gz) · [Grades](summary.json) · [Omission analysis](review.json) · [Checksums](files.sha256)

![Each marked point uses a cross-fitted public prediction. The lost opening on 188412 was a smaller rise than estimated.](rise.png)

## What can be learned before the next strike?

[CL1895](../cl1895_shared_reversal/README.md) found four additional pairs and five lost openings across earlier simulated drops. Each gain had room to give up height on the first powered opportunity. Its unchanged rise was at least 69 mm. Every loss came from 50.2 mm or below. **These values came from hindsight.** This study uses them to motivate a single fixed ramp chosen before replay. These are related development histories, with prior bouncing practice, no new evaluation release and no physical observations.

At the first nonzero CL1895 correction, take the incoming speed estimate u in m/s and revised rebound ratio r from the public controller. Assume .17 m/s upward blade speed. A simple reflected departure speed is r × |u| + (1+r) × .17. Convert its square to millimetres of rise by multiplying by 1000 / 19.62. The trained model adds a linear correction to this nominal estimate. Inputs include nominal rise, remaining optical horizon, elapsed reads, ratio, current mean response estimate, speed from two encoder readings and the last target's position gap. Project the last two quantities onto the nominal Ready vertical tangent. No condition or release-height labels enter the readout.

Fit ridge regression with penalty five on eight scaled features including a constant. Use the [CL1862](../cl1862_arc_balance/README.md) regular-clock camera rise following the second visible low on each unchanged training film. Clip positive eligible labels at 120 mm and skip missing estimates. Of 34 possible cues across [CL1884](../cl1884_short_flight/README.md) and [CL1891](../cl1891_release_coverage/PROTOCOL.md), 32 supplied lessons. Exclude the entire four-offer history at every height when predicting a member or its re-aimed counterpart. This leaves 24–30 lessons. Use all 32 for the distinct [CL1889](../cl1889_setup_generalization/PROTOCOL.md) histories. No fit uses CL1889 or [CL1898](../cl1898_aim_margin/PROTOCOL.md) as a donor. This measures transfer of a prior across histories. There is no chronological within-test update of that prior.

## Forecast quality

Grade against the simulation's actual rise after contact two on the unchanged path, where the contact occurs before expiry. This evaluator measurement never supplies a lesson. Report prediction time before contact separately since a late forecast cannot change an earlier hit. Each compared mean is fitted from the same public training lessons.

| Panel | Offers / active | Forecasts / graded / before contact | Median lead | Mean absolute error in mm, learned / nominal / mean |
|---|---:|---:|---:|---:|
| CL1884 development | 24 / 22 | 14 / 14 / 13 | 51 ms | 15.85 / 14.27 / 22.40 |
| CL1891 +40 mm | 24 / 21 | 11 / 11 / 11 | 77 ms | 14.57 / 17.62 / 22.02 |
| CL1891 +80 mm | 24 / 14 | 9 / 9 / 9 | 72 ms | 12.38 / 10.25 / 24.30 |
| CL1889 varied | 36 / 35 | 25 / 24 / 22 | 52 ms | 12.04 / 13.40 / 19.44 |
| CL1898 aim +80 mm | 24 / 22 | 15 / 15 / 15 | 78 ms | 12.45 / 13.63 / 24.77 |

On timely varied cues error was 12.34 vs 14.40 mm. Only five of the 24 graded varied forecasts left more than two reads, versus twelve of fifteen after the aim check. Omitting the fifth history from the grading set reversed the improvement to a 1.42 mm disadvantage on varied and .96 mm on aim. On the earlier +80 mm set the learned correction had higher error after every single-history omission.

Of the 74 forecasts, the original full change gained a pair on seven, lost an opening on seven and tied on 60. The learned mean predictions on these sets were 70.0, 55.1 and 51.6 mm. The [inventory](summary.json) includes every case. Predictions overlap. For example the +40 mm gain on 188420 was predicted at 48.5 mm and the aim loss on 188412 at 65.9 mm. The counts include related heights and repeated camera histories. Seven of nine common +80 mm forecasts were exactly unchanged after the aim check. These panels cannot be pooled as independent evidence.

## Action comparison

Multiply each CL1895 camera correction by a fixed strength for this offer, zero at 50 mm or lower and rising linearly to one at 68 mm. The optical correction still changes each read. Preserve the normal readout, encoder learning, limits, visual eligibility and stopping checks. The nominal branch uses the same ramp. Also compare the complementary strength, half learned strength and fixed one-half. Every prior unchanged and full CL1895 pitch command and shifted score was reproduced. Pan, roll, camera cues and expiry remain recorded. The new pitch motion and contacts change under the original mechanical responses. No responsive imagery after changed actions. All 18 panel-specific holds stayed idle.

Each entry is total powered lifts / offers reaching two. Count consecutive contacts from the second physical hit before expiry at over 50 mm/s and at least 45 mm rise. No branch reached three.

| Role | Development | +40 mm | +80 mm | Varied | Aim +80 mm |
|---|---:|---:|---:|---:|---:|
| Unchanged | 9 / 1 | 12 / 1 | 9 / 3 | 13 / 0 | 15 / 3 |
| Full earlier correction | 8 / 2 | 12 / 2 | 11 / 5 | 11 / 0 | 16 / 6 |
| Learned prior | 7 / 1 | 12 / 1 | 11 / 5 | 13 / 0 | 17 / 6 |
| Nominal physics | 9 / 1 | 12 / 1 | 10 / 4 | 13 / 0 | 17 / 5 |
| Complement | 9 / 2 | 12 / 2 | 9 / 3 | 11 / 0 | 15 / 3 |
| Half learned | 8 / 1 | 12 / 1 | 10 / 4 | 13 / 0 | 16 / 4 |
| Fixed half | 7 / 1 | 11 / 1 | 10 / 4 | 11 / 0 | 16 / 4 |

Across varied, +40 and +80, the learned prior kept both +80 mm gains, one after excluding the best history, and lost no openings. Both earlier development losses remained. On aim the gain disappeared after excluding the best history. The nominal control still gained one. Read the two most informative changes among the **eight newly activated aim offers** together. On these offers the learned prior and unchanged player both earned six.

- **188420** had 90.6 mm available. The learned 70.1 mm forecast used the full treatment. The first rise fell to 66.6 mm and the next rose from 38.8 to 51.1 mm. Nominal predicted 60.1 and reached 44.7 mm on that next rise. The extra pair survived all 13 offsets at 45 mm.
- **188412** had only 57.8 mm. The 65.9 mm forecast gave .88 strength. The opening fell to 41.7 mm. The nominal 53.6 mm estimate preserved it at 54.3 mm. Half learned also retained it at 47.4 mm. Neither recovered a pair.

## Motion costs

Each cell compares unchanged with learned. Timing floors sum the minimum of 13 reissues per offer at offsets through ±10 ms. Motion covers five joints on matched 30 Hz windows. Compare rapid turns, duration-weighted jerk per speed and mean measured travel over 500 ms after actual expiry. Measured speed stayed within 1% throughout. The [scorer](../../scripts/continual/reversal_margin_score.py) also reports issued movement and contact deadlines.

| Panel | 45 / 50 mm floors | Rapid measured | Rapid issued | Jerk per speed | Travel ° |
|---|---:|---:|---:|---:|---:|
| Development | 5 / 5 → 6 / 6 | 7 → 10 | 6 → 13 | 439 → 449 | .219 → .225 |
| +40 mm | 11 / 10 → 11 / 8 | 13 → 19 | 13 → 28 | 439 → 450 | .498 → .498 |
| +80 mm | 8 / 7 → 11 / 7 | 9 → 19 | 12 → 24 | 415 → 433 | .686 → .769 |
| Varied | 9 / 6 → 9 / 5 | 8 → 8 | 10 → 11 | 431 → 437 | .132 → .118 |
| Aim +80 mm | 14 / 13 → 17 / 12 | 15 → 31 | 20 → 48 | 412 → 443 | .591 → .637 |

On aim the half learned response reduced rapid turns to 20 and jerk per speed to 427. It still exceeded unchanged on both measures, and the 50 mm floor stayed at 12. Stop before further rendering. Predicting remaining height alone does not estimate how much height a particular change will consume. A later study should distinguish those quantities before using another threshold. No hardware or live-system changes.

## Reproduction

Use the CL1885 environment in the repository root. Existing numerical archives are checked in place, and the chart is regenerated.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl MPLBACKEND=Agg
sha256sum --quiet -c artifacts/cl1899_reversal_margin/files.sha256
taskset -c 1 .venv/bin/python -B -m scripts.continual.reversal_margin_replay
taskset -c 1 .venv/bin/python -B -m scripts.continual.reversal_margin_score
taskset -c 1 .venv/bin/python -B -m scripts.continual.reversal_margin_review
taskset -c 1 .venv/bin/python -B -m pytest -p no:cacheprovider -q tests/test_reversal_margin.py
```

Seven tests passed. The first replay used 52.34 CPU seconds and the second reproduced every archived record in 53.00. Scoring, review and tests used 3.55 more, for 108.89 CPU seconds on a single core excluding development and inspection.
