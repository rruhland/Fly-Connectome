# CL1904 · Time the side camera from horizontal blade travel

An encoder prediction of horizontal motion provides a useful camera age in simulation. On the new paired releases the current measurements alone cut the number of errors in a vertical recoil flag from 7 at 55 ms to 3. Carrying a running mean gave 4 errors. A separate test of predicting the second contact got **worse** after correcting frame age. A follow-up using earlier visible lows improved that forecast after first use. These results support an offline measurement check and a new motion experiment. All player actions were unchanged.

[Protocol](PROTOCOL.md) · [Fit](FIT.md) · [Arrival forecast](ARRIVAL.md) · [Ready v3](EXPORT.md) · [Post hoc learning](LESSON.md)

![Timing error and displacement decisions](errors.png)

## Paired experiment

For 20 new development drops simulate the same body, camera noise and launch twice, with and without CL1901's reaction force. Each of four histories contains five offers, with an unannounced 30 ms camera delay change on the third and fourth before restoring the first delay. The direction alternates. Each member runs a separate learner. Seed 190406 failed to activate in both branches. Two further holds 190425–26 stayed idle in both. This leaves 19 readable pairs. The historical comparison has 23 of 24 readable pairs from CL1901. Neither set is a sealed test.

Use the horizontal center of the blade and predicted horizontal displacement from three measured pitch angles. A side camera can reveal age because the center follows the shaft even when a vertical impulse deflects the face. Interpolate the encoder prediction against host time, censor close approaches and estimate age with nuisance offset and scale. Retain the supplied prior when movement or coverage is insufficient. The only change in the recoil calculation is the age used to estimate a downward residual of at least 1 mm. A flag is evidence of displacement, not confirmation of contact. Only the evaluator uses rendered exposure midpoints, force condition and contact times.

At first rise only 4/38 new streams supplied enough motion to fit. Running memory made 8 errors, current-only 6 and fixed 55 ms 7. Waiting two more reads gave 38/38 fits, all before second contact, reducing median lead from 162.5 to 95.8 ms. The actual ages ranged from 20.32 to 79 ms.

| Age source | Mean absolute error, ms | False flags | Missed reactions | Total errors on 32 later streams |
|---|---:|---:|---:|---:|
| 40 ms | 18.42 | 4 | 7 | 9 |
| 55 ms | 16.23 | 5 | 2 | 6 |
| CL1901 vertical history | 18.96 | 5 | 5 | 8 |
| Running mean then fit | 7.07 | 3 | 1 | 4 |
| Current only | 6.56 | 3 | 0 | 3 |
| Latest then fit | 6.80 | 3 | 1 | 4 |
| First then fit | 7.02 | 2 | 1 | 3 |
| Previous only | 18.39 | 5 | 4 | 8 |
| Reversed axis | 42.65 | 14 | 0 | 11 |
| Exact midpoint, evaluator | 0 | 0 | 0 | 0 |

For running memory the first, repeat, change, repeat and restoration errors in ms were 6.00, 4.76, 9.32, 8.21 and 6.81. Flag errors were 0, 1, 1, 1 and 1. On later offers the four histories made 2/0/0/2 errors versus 2/1/1/2 at 55 ms, 3/1/1/4 at 40 ms and 3/2/1/2 for vertical history. The primary advantage survives deleting any history. There is no evidence for learning the camera delay across offers over simpler horizontal controls.

In CL1901, 35/46 fit, 42/46 were timely and median lead was 97.5 ms. Running and current both recovered 22/23 reactions without false flags. Fixed 40, fixed 55, vertical history and exact midpoint missed 12, 3, 10 and 0 respectively.

## Forecasts and lessons

At the first eligible optical revision subtract estimated camera age and add back the original 40 ms assumption. Mean absolute second-contact error on all 38 timely forecasts rose from 19.95 to 26.34 ms using current age and 26.25 using running memory. On CL1901, 40/46 timely forecasts worsened from 11.51 to 26.03 ms for current age. The forecast already has a phase bias.

After seeing both panels we asked if previous camera lows could teach that bias. Observe the next optical low only after the confirming rise. Store `host low time − (original predicted contact + 40 ms)`, clipped to ±100 ms. The same camera delay cancels from the lesson. Average previous lessons in that history and apply to the current age correction. Lessons were visible in 38/38 new and 45/46 historical streams. No contact times teach this correction.

| Mean absolute error, ms | New later (32) | Historical later (30) |
|---|---:|---:|
| Original | 19.48 | 11.01 |
| Running lesson with current age | 10.74 | 9.32 |
| Latest lesson | 12.89 | 12.03 |
| Frozen first lesson | 12.48 | 9.02 |

In the new later cases, keeping 40 ms with the lessons gave 22.04 ms, using current age without lessons 25.38 and reversing the lesson 54.09. Running lessons improved 24 and worsened 8. The gain over original after any history deletion was at least 6.58 ms on new and 0.38 ms on historical data. First use deteriorated from 22.48 to 31.44 ms on 6 new and from 13.03 to 27.89 on 10 historical forecasts. This follow-up needs independent validation and a fallback on first use. No conclusions about return skill, retention or hardware transfer follow from timing alone.

## Physical support and offline check

Desk 65 attempts 51–58 at aa3cc1bef6b00afbc245c7d67bfe72e262ec0a91 all show a first near-face reversal. Median encoder sample counts at confirmation and two reads later are 6 and 8, with projected travel from activation of 3.35 and 7.83 mm. Only 1–4 clean side stamps per attempt are published at least 55 ms after activation by the later deadline, median 2, spanning a median 1.36 mm of estimated motion. Published centers are relative. They cannot establish the actual camera age.

The offline v3 reader checks the assumed side orientation and sensitivity of the residual to timing. [Example](example.json) is synthetic and contains only the required numeric streams, with unused pan and roll zeroed and no wrist observations. Using a fixed radius from the first five visible measurements reproduced all 38 current-only decisions, with age differing by at most 0.047 ms. This does not calibrate a physical camera or authorize any change in settings.

## Reproduce

Run from the repository root with the CL1901 data and historical git object available. Panel generation resumes completed files. Use a separate clean output copy to regenerate them from scratch. The recorded CPU total for generation, scoring, exports, review, figure and tests was 279.44 s, excluding development and inspection.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1 MPLBACKEND=Agg
for part in panel score lesson export plot
do
    taskset -c 3 .venv/bin/python -m scripts.continual.shaft_clock_"$part"
done
taskset -c 3 .venv/bin/python -m scripts.continual.shaft_clock_review artifacts/cl1904_shaft_clock/example.json
taskset -c 3 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_shaft_clock.py
sha256sum -c --quiet artifacts/cl1904_shaft_clock/files.sha256
```
