# CL2061 · Earlier optical motion predicts late lift on synthetic flexible tools

**The second-encounter test missed its criterion.** Across 52 nominal MJPG second contacts the error fell 3.3 mm/s, short of 5. The gain disappeared when room 3 was omitted. Every second contact already cleared the 50 mm/s speed test, even though the combined height and speed test produced only 35 powered openings. The strongest evidence is for a subsequent test of later contacts. Across 106 later encounters error fell from 27.6 to 13.6 mm/s and the learner gained six speed judgments while displacing one.

[Protocol](PROTOCOL.md) · [Summary](summary.json) · [Measurements](measurements.json.gz) · [Exploratory loss analysis](attribution.json)

## What was available

Reuse the [CL2049](../cl2049_desk_stress/README.md) carry histories through the last enabled read of each prior activation. All nominal and shifted panels had 54 activations out of 64 offered. On each, face displacement and rounded pitch were adequate for an update. Host stamps were verified against exposure delivery. The [public estimator](../../scripts/continual/flex_read61.py) uses the CL1307 vertical tangent, stationary side radius and four two-mode hypotheses from CL1938. Match the displacement integrated over five shutter samples to side marks after 90 ms, centering each trace and fitting a scale with a ridge toward one. Require eight marks and 5 mm rigid travel. Accumulate Huber loss with a 1.5 mm cutoff across completed activations and marginalize age from 20 to 75 ms in 5 ms steps using relative weights exp(−loss/2). This synthetic library includes the actual modes and exposure ages on the principal comparison.

Every active receipt produces speed forecasts at 22 fixed knots per interval for each of two upcoming 30 Hz intervals. Use observed rounded history and the historical nominal CL2019 actuator to forecast pitch increments assuming the new target holds. The actual player may change it at the next read. The evaluator selects the matching knot 33–67 ms before each encounter. The model never sees an impact time. Its target is upward speed at the point of contact. It predicts vertical center motion, so tilt, off-center impacts and errors of the linear approximation remain. The mean absolute difference between true vertical center speed and actual lift alone was 21.0 mm/s at the second nominal encounter. No policy, movement onset or expiry changes.

## Matched error in mm/s

Each cell gives frozen prior / online / wrong room. The prior weights all four prototypes equally. Wrong uses completed histories through the preceding offer from room i+4 modulo 8. The final column uses center vertical speed at the middle of every second interval ending by expiry, including intervals with no contact.

| Movement and camera | Second | Third or later | Active windows |
|---|---:|---:|---:|
| Nominal MJPG | 30.6 / 27.3 / 36.3 | 27.6 / 13.6 / 42.8 | 22.4 / 11.2 / 34.1 |
| Nominal projected | 30.0 / 27.2 / 35.0 | 26.4 / 12.2 / 41.0 | 22.2 / 11.0 / 34.0 |
| Earlier opening projected | 29.5 / 26.0 / 31.6 | 27.6 / 13.7 / 43.9 | 26.3 / 15.9 / 36.7 |
| Later opening projected | 30.6 / 31.9 / 38.7 | 25.1 / 11.3 / 41.4 | 20.6 / 10.9 / 32.7 |
| Teacher transfer | 23.3 / 21.0 / 31.0 | 33.0 / 12.6 / 53.9 | 25.3 / 12.6 / 36.6 |
| Teacher swapped | 24.2 / 21.3 / 32.2 | 30.1 / 12.0 / 51.0 | 24.7 / 12.5 / 39.1 |
| Teacher 25% blend | 21.0 / 22.3 / 26.8 | 31.8 / 24.5 / 43.9 | 24.6 / 18.4 / 31.1 |
| Teacher 75% blend | 21.0 / 22.7 / 24.9 | 29.6 / 19.6 / 48.2 | 24.3 / 16.9 / 33.9 |

* **First update.** On MJPG the correct tool received greatest weight after each room's first accepted activation. The online and first-only rules selected it on all 46 subsequent active offers. A rigid match absorbed 12.2 ms of extra apparent age on average, reduced to zero on the joint fit. The first-only and continuing estimates both gave 27.3 second and 13.6 later. The no-history second encounter MAE was 53.1 with either method. Across offers 1–4, second error went from 38.6 to 30.6. Across 5–8 it rose from 22.6 to 23.9. Of 52, online improved 25 and worsened 19.
* **Later transfer.** Third and subsequent encounters are a selected sample of surviving flights. Of 106, 45 passed the speed test. Frozen missed four and falsely accepted four, online missed one and falsely accepted two. Earlier and later opening shifts respectively gained 8 and lost 1, then gained 8 and lost 3. At the shorter 0–33 ms lead nominal MAE fell 32.6 to 22.6 second and 26.5 to 11.5 later.
* **Privileged checks.** Supplying the exact continuous-valued encoder endpoints including the future improves nominal second online error from 27.3 to 22.1 and later from 13.6 to 11.1. The combination of correct tool and future endpoints gives 20.2 and 9.5. Tool alone gives 25.1 and 12.6. On blends the label diagnostic mixes two predictions linearly, which need not reproduce an interpolation of the physical parameters. Values with a fixed 40 ms lag were 28.6 and 19.7 on nominal MJPG. Supplying true lag recovered 27.3 and 13.6.
* **Camera sensitivity.** On teacher transfer the camera-age-only intervention set exposure age to 20 or 70 ms. It left online lift predictions effectively unchanged. A fixed 40 ms assumption introduced a mean absolute change of 34.5 mm/s at the same 115 later times. Outside the bank the nominal learner assigned greatest weight to the nearer parameter endpoint on 29/46 and 28/46 post-first active offers, with age bias of +5.3 and +6.1 ms. The broad conclusion about optical discrimination is conditional on the response library.

## Same motion, different deadlines

Calibrate on the CL2049 nominal movements with freshly projected side marks. Before adding each offer, score on the different [CL2057](../cl2057_desk_authority/PROTOCOL.md) joint teacher movement at the original active times. Teacher actions were obtained with privileged simulation search. Swap only the flex modes with the paired room and verify the original and exchanged [CL2058](../cl2058_desk_law/PROTOCOL.md) contacts and grades exactly. The two arms deliver identical receipts and encoder movements. When marks are withheld their forecasts are identical too.

At the original 115 later encounter times, center-speed differences between tools averaged 56.3 mm/s in magnitude. The updated estimate missed their difference by 5.2 mm/s and correctly identified both sides of 14/18 opposing speed decisions. For the 25% vs 75% blend this became 43.6, 21.3 and 8/15. Of 33 original times on the 11 lost triples, 23 differences exceeded or equaled 50 mm/s. The model identified 21 directions and both sides of 2/3 threshold changes.

[Exploratory attribution](ATTRIBUTION.md) on the 11 triples shows why this information alone is inadequate. The third impact moved 8 ms earlier on average and lift fell 182 to 73 mm/s. The fourth arrived **48 ms earlier** and lift fell 166 to −6 mm/s. Using the original fourth deadline, the updated forecast still gave +88 mm/s on the swapped tool and flagged one low stroke. Using the swapped deadline it gave −9 and flagged nine. Eight were actually too slow. Across triples, four runs first broke on clearance alone, two on speed alone and five on both.

All input histories here are synthetic. Shared rooms and repeated movements make the counts dependent. The historical library, clean clock, linear interpolation between encoder reads and unchanging tool favor identification. Neither these forecasts nor the teacher substitutions demonstrate adaptability on a physical paddle, readiness or better play. A future later-return intervention needs sensory feedback about the changed flight.

## Reproduction

Run from the repository root using CPU 2. Omit recording flags to verify all existing data exactly. In a fresh artifact directory retaining both protocols, append `--record` to the three study commands in order. Measurement used 11.14 process seconds on the original run.

```bash
export PYTHONPATH=.:src:/workspace/scratch/cl709/cv OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MUJOCO_GL=egl LP_NUM_THREADS=1 PYOPENGL_PLATFORM=egl PYTHONDONTWRITEBYTECODE=1
taskset -c 2 .venv/bin/python -m scripts.continual.flex_read61_study
taskset -c 2 .venv/bin/python -m scripts.continual.flex_read61_report
taskset -c 2 .venv/bin/python -m scripts.continual.flex_read61_losses
taskset -c 2 .venv/bin/python -m pytest -q -p no:cacheprovider tests/test_flex_read61.py
sha256sum --check artifacts/cl2061_flex_read/files.sha256
```

The summary arrays follow the stored scores and roles keys. Each measurement starts with receipt index, interval sample number, target and center speed, then the listed forecasts, in mm/s. Matched and window targets are center speed. Other encounter targets are actual lift. Age arrays list rigid then jointly inferred. First and online count exposure after a completed activation only.
