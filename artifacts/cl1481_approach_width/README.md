# CL1481 · A wider transition reduced jerk without changing a single nominal return

[Protocol](PROTOCOL.md) · [Readout and native comparison](../../scripts/continual/approach_width.py) · [Paired results](results.json) · [Offline checks](../../tests/test_approach_width.py) · [Hashes](SHA256SUMS)

**Stop before learning a width preference.** Widening the change from approach to terminal joint rates changed all 117 command sequences. It left every nominal contact and legal outcome unchanged. Even with ±1 mm height changes, no approach reliably favored either width. Mean measured jerk relative to speed fell by 7.9% at two ticks of delay and 8.9% at three. Keep the six-tick transition as a smoothness comparison only.

## What changed

Use [CL1475](../cl1475_queued_motion/README.md)'s clock policy on the 93 [CL510](../cl510_rolling_cuts/README.md) development opportunities from 24 games. The player receives a public forecast and uses a supplied delay to shorten the movement clock. Its writes enter a FIFO at 60 Hz. The three-tick test repeats just the same 24 openings. Keep the [CL908](../cl908_intercept_memory/README.md) retrieval, starting pose and joint limits. Replace the integral of a four-tick linear change of rate with a six-tick one centered at the same time, four ticks before the forecast strike. Hold the first four commands, planned joint displacement, terminal rates and follow-through fixed. Both reference paths coincide from one tick before forecast contact onward in continuous time. Check this on the bounded, accumulated references from the first integer sample in that interval. No fallback fired.

All 117 four-tick sent hashes, step counts, contacts and legal grades matched CL1475. Reissue nominal outcomes with a separate native tape evaluator. For each height change reissue the full planned commands from the same public forecast, even where the nominal attempt stopped early. The median maximum difference between measured joint angles over the paired window was .0165 rad at two ticks of delay and .0174 rad at three. These motion changes reached the encoders.

| Delay and scope | Width | Contact | Legal | Opening | First six games | Legal at all three heights |
|---|---:|---:|---:|---:|---:|---:|
| Two ticks, all 93 | 4 | 86 | 70 | 23 | 20 | 64 |
| Two ticks, all 93 | 6 | 86 | 70 | 23 | 20 | 64 |
| Three ticks, 24 openings | 4 | 24 | 23 | 23 | 6 | 21 |
| Three ticks, 24 openings | 6 | 24 | 23 | 23 | 6 | 21 |

Each nominal net was zero before and after omitting the best launch. At two ticks, the wider transition lost one return at −1 mm on launch 7223, leg 4, and gained one at +1 mm on 15085, leg 2. Both failed at nominal height with both widths. The other 349 of 351 paired grades matched. Legs are zero-based. The extra heights and repeated openings share histories, so they cannot be counted as independent evidence.

## Matched motion

Each cell gives the mean across paired approaches. Use the shorter available motion within each pair, 22–46 readings at two ticks and 46 at three. For all five joints sum absolute increments in radians for travel. Count adjacent opposite increments when each exceeds .001 rad. Divide RMS jerk by RMS speed in s⁻². Use the CL1475 definitions, with a common window for the two widths here. CL1475 used a common window across more policies, so some motion averages differ.

| Delay | Width | Issued travel | Turns | Jerk/speed | Measured travel | Turns | Jerk/speed |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 2.705 | .99 | 486 | 2.774 | 4.56 | 752 |
| 2 | 6 | 2.677 | .92 | 450 | 2.734 | 4.02 | 693 |
| 3 | 4 | 1.937 | .96 | 517 | 2.025 | 5.21 | 907 |
| 3 | 6 | 1.910 | .88 | 471 | 1.976 | 4.33 | 826 |

Issued jerk per speed fell on every approach. Measured jerk per speed rose on 10/93 and 2/24. Measured turns increased on 23/93 and 6/24 despite the mean reduction. This comparison omits optical revisions and continuous recovery into the next return. It cannot establish a gain from practice, hardware smoothness or transfer to bouncing. Neither prespecified advancement criterion passed.

## Reproduction

From the repository root, use the native CL1475 environment. The checks run without simulator setup. To repeat the native comparison, use a disposable checkout with the protocol present and the results path absent. The generator creates its output exclusively. CPU time varies.

```sh
sha256sum -c artifacts/cl1481_approach_width/SHA256SUMS
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
export MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
.venv/bin/python -m pytest -q -p no:cacheprovider tests/test_approach_width.py
.venv/bin/python -m scripts.continual.approach_width
```

The generator used 44.89 CPU seconds through result assembly including child compilation, 47.30 CPU seconds including shutdown, and 59.89 s elapsed on one core. Eight final tests passed in 1.63 s, 2.22 CPU seconds including interpreter overhead. The seven-test preliminary pass used 1.50 CPU seconds.
