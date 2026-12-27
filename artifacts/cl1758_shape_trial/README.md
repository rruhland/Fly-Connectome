# CL1758 · A better arm forecast and a missed opening

**The two-lift advantage from [CL1752](../cl1752_prior_challenge/README.md) disappeared on 12 fresh starts.** The untrained observer, the observer with learned covariance and the simple one-tap constraint earned the same 15 powers on the same releases. Freezing the learned estimate after Ready earned 17. The two extra powers came on a single release where the active learner made better predictions. Keep the original player.

[Plan](PROTOCOL.md) · [Generation](../../scripts/continual/shape_trial.py) · [Extra references](REFERENCES.md) · [Reference generation](../../scripts/continual/shape_reference.py) · [Verification](../../scripts/continual/shape_trial_score.py) · [Summary](summary.json) · [Data](results.json.gz) · [Tests](../../tests/test_shape_trial.py) · [Hashes](files.sha256)

## Each player gets its own images

Use 12 new simulated arms and releases, each with zero bounce history at startup. Cross four camera delivery schedules with three types of joint response. The blocks have a single damped response, a second transient mode, then two modes with mixed fast and slow joints. Vary drop height, placement, angular offset, spin, lateral speed, delivery age and rebound. Keep the settled gain calibrated. The schedules and collision model remain familiar. The rate controller has practiced bouncing already. This screen tests the value of prior response estimates for the first drop after ordinary Ready. It cannot establish acquisition of a new task, retained table play or performance on hardware.

The observer receives the last idle command and preparation commands through the penultimate write with the corresponding 60 encoder readings. Each of the four primary observers starts with the same generic impulse mean. Each joint gets the same total Ready variance of 32 squared encoder counts converted to degree units. **Cold** distributes it equally across all eight coefficients. **Boundary** fixes the first coefficient at zero and distributes it equally across the other seven. **Shape** uses only the relative covariance within each joint learned from CL952 table movements. All three use the same untrained covariance during play. **Frozen** starts like Shape and disables within-drop response updates. The rate law, camera feedback and encoder feedback stay active. The observer has no access to setup identifiers or simulated state.

The first two completed releases tied and generation cost allowed both [extra references](REFERENCES.md). We fixed these before generating either reference. **Prior** uses the original broad table estimate without incorporating Ready. **Table** uses CL1750's complete conditioned table estimate with learned uncertainty during play. Each actor got its own subsequent images and measurements, yielding 72 histories and two extra unlaunched Shape holds. Never treat six actors, two thresholds or shifted flights as independent launches.

The verifier reconstructed the Ready estimates, 2,105 rate decisions, delivery clocks, masking and 10,804 actuator receipts including the holds. A separate mechanical replay matched issued commands, measured pitch trajectories and nominal contacts. Using the recorded Cold images and expiry with each observer's own encoder feedback also reproduced each nominal grade and minimum on all releases. This latter check holds vision fixed after an action changes. It shares the same 12 starts.

## Forecasts and lifts

Score the initial model on the first five available encoder increments from the same Cold trajectory, before making any active updates. Mean absolute error in counts gives equal weight to each joint, read and release. All 60 intervals were present. The first column singles out the first interval. Count successive powers from physical contact two, with upward paddle speed above 50 mm/s and rise of at least 45 or 50 mm before expiry. Both nominal grades agreed on every offer. Minima sum the worst grade per release over 13 free-flight shifts from −10 to +10 ms in 1/600 s steps with commands fixed.

| Observer | First | Five | Powers 45 / 50 | Reach 1 / 2 | By block | Minima 45 / 50 |
|---|---:|---:|---:|---:|---:|---:|
| Cold | .490 | 1.086 | 15 / 15 | 11 / 4 | 6 / 3 / 6 | 13 / 12 |
| Boundary | .056 | .946 | 15 / 15 | 11 / 4 | 6 / 3 / 6 | 13 / 12 |
| Shape | .172 | .915 | 15 / 15 | 11 / 4 | 6 / 3 / 6 | 14 / 13 |
| Frozen | .172 | .915 | 17 / 17 | 12 / 5 | 6 / 5 / 6 | 14 / 14 |
| Prior | .236 | 1.486 | 15 / 15 | 11 / 4 | 6 / 3 / 6 | 13 / 12 |
| Table | .170 | .968 | 15 / 15 | 11 / 4 | 6 / 3 / 6 | 14 / 13 |

Shape reduced five-read error by 15.8% against Cold, with a positive average reduction under every setup omission. Its 3.3% reduction against Boundary missed the 10% criterion and reversed on removing 175807. Boundary had zero first error on 10 launches. Its simpler assumption is already a strong competitor. All medians were one. No player reached three, four or eight.

Shape tied Cold and Boundary on every nominal launch. Its one extra minimum at each height came on 175810 at 45 mm and 175811 at 50 mm. Frozen's extra pair on 175806 held on all 13 offsets at both heights. On 175812 it lost the pair at both heights on the three most negative shifts. Each Shape hold stayed inactive.

## Movement

Five-axis speed in °/s and jerk per speed in s⁻² are means of per-setup values on 335 common active intervals. Both columns show measured / issued values, as do rapid turn counts over the entire active movement. A rapid turn follows another reversal within three ticks on that joint, considering speeds above 3°/s in magnitude. Active updates count prior nonzero command windows while decisions were still permitted. The total includes later hold updates through the end of the observation. Changes group the first difference from Shape by active command, after checking identical earlier observations.

| Observer | Active / all updates | First change 1 / 2 / 3 / later / none | Speed | Jerk per speed | Rapid turns | Peak travel |
|---|---:|---:|---:|---:|---:|---:|
| Cold | 323 / 403 | 0 / 1 / 6 / 4 / 1 | 20.04 / 24.72 | 488 / 562 | 7 / 15 | 1.276° |
| Boundary | 323 / 403 | 0 / 1 / 6 / 4 / 1 | 20.06 / 24.74 | 487 / 563 | 7 / 15 | 1.276° |
| Shape | 336 / 414 | 0 / 0 / 0 / 0 / 12 | 19.98 / 24.76 | 494 / 573 | 8 / 16 | 1.289° |
| Frozen | 0 / 0 | 0 / 1 / 6 / 5 / 0 | 19.99 / 25.07 | 488 / 565 | 9 / 18 | 2.019° |
| Prior | 343 / 420 | 0 / 1 / 5 / 6 / 0 | 19.83 / 24.58 | 483 / 557 | 10 / 15 | 1.444° |
| Table | 343 / 419 | 0 / 0 / 8 / 3 / 1 | 19.94 / 24.56 | 489 / 563 | 8 / 13 | 1.659° |

Travel uses 500 ms of measured actuator motion after expiry on 11 common stops. On 175806 the Frozen, Prior and Table runs were still active at the record end. Shape needed a simulated hold extension of 14 intervals there, giving .253° travel. The peak over all available stops was unchanged. The extra turns and higher peak travel also fail the Shape advancement criteria.

## What did the early updates learn?

[Exploratory plan](PREFIX.md) · [Code](../../scripts/continual/shape_trial_prefix.py) · [Data](prefix.json.gz)

After seeing the loss on 175806 we isolated the first two response updates on each actual Shape and Frozen history. The model then remained fixed for prediction. Supply the next five issued movements as regressors and use the corresponding encoder increments as targets. Displacement error integrates predicted and observed increments from the last common read within each comparison. All 60 future intervals were available on both sets of recordings.

The rate controller reads only the sum of the first three coefficients per joint. Split the two-update change into its projection onto that sum and the perpendicular remainder. Projection distributes the change in sum equally over the first three coefficients. Remainder preserves the original sum. Compare the forecast from adding either part alone. Each entry gives errors in counts on **Frozen / Shape** movements.

| Estimate | Next increment | Five increments | Five displacements |
|---|---:|---:|---:|
| Frozen | 1.322 / 1.327 | 1.425 / 1.418 | 2.013 / 2.005 |
| Two updates | 1.080 / 1.095 | 1.298 / 1.285 | 2.026 / 2.080 |
| Projection only | 1.096 / 1.112 | 1.353 / 1.346 | 2.184 / 2.233 |
| Remainder only | 1.291 / 1.294 | 1.356 / 1.349 | 1.852 / 1.856 |

Projection alone reproduced the updated third movement. Remainder alone kept the frozen third movement and lowered five-increment error on all 12 histories of each actor. Eleven starts had identical first two movements and measurements. The exception was 175807. In all six matched starts where the third command changed, the two updates lowered five-increment error on both actors' movements.

On **175806** both actors first issued [7, 7, 7] and [8, 8, 8] with observed changes [0, 0, 0] and [3, 3, 2] counts. The update raised the body readout from [.562, .450, .622] to [.703, .650, .647]. The next change rose from [7, 4, 7] to [8, 7, 8]. Five-increment error fell from 1.267 to .892 on the Frozen movement and from 1.772 to 1.238 on the Shape movement. Displacement error also fell from 1.801 to 1.483 and from 2.375 to 2.182 respectively. Both paddles gave enough rise on contact two. Frozen reached 72.64 mm/s at 540 ms and Shape reached 18.02 mm/s at 545 ms. All subsequent decisions and camera histories could differ. The third command marks the start of the divergence. This test cannot assign the later loss to that command in isolation.

The measured predictor improvement can coexist with a poor action. A follow-up should test how the controller uses those estimates, with independent starts and matched movement costs. The decomposed variants above were only scored as predictors.

## Reproduction

Check the published archive from repository root with `sha256sum -c artifacts/cl1758_shape_trial/files.sha256`. The tests run directly on the published files. To regenerate in a separate copy, retain the plans, both generation hash lists, scripts and prior studies, leaving the generated JSON files absent. The generation commands use the existing Python, Node, C++, OpenCV and EGL environment. CPU measurements in cost records vary, so regenerated metadata and dependent hashes will differ.

```sh
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 LP_NUM_THREADS=1
export MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
sha256sum -c artifacts/cl1758_shape_trial/generation.sha256
sha256sum -c artifacts/cl1758_shape_trial/references.sha256
taskset -c 2 .venv/bin/python -m scripts.continual.shape_trial 0 4
taskset -c 2 .venv/bin/python -m scripts.continual.shape_trial 4 14
taskset -c 2 .venv/bin/python -m scripts.continual.shape_reference prior
taskset -c 2 .venv/bin/python -m scripts.continual.shape_reference table
taskset -c 2 .venv/bin/python -m scripts.continual.shape_trial_score
taskset -c 2 .venv/bin/python -m scripts.continual.shape_trial_prefix
taskset -c 2 .venv/bin/python -m scripts.continual.shape_trial_report
taskset -c 2 .venv/bin/python -m pytest -p no:cacheprovider -q tests/test_shape_trial.py
```

Generation used 211.07 CPU seconds for the four primary actors and holds, then 57.96 and 58.00 for the references. Full replay used 96.42, exceeding the 80-second scoring reserve. The total including early checks, follow-up and tests was approximately 438.5 CPU seconds.
