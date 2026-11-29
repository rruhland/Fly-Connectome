# TT176 camera-only continuing motor branch

The initial physical comparison uses the same `EfficientStable` motor policy, exact TT166 starting bank, measured opening, independent uniform opponent draws, 96 assigned card order and ordinary online credit as the original ordinary-RGB TT176 arm. The first 16 camera-duty assignments are the only ones enabled initially. Only the forward model receives the TT139/TT155 coalesced, public outbound-duty observer. The standard camera state remains the original input to the raw field, motor memory queries and earned fragments. No early warning classifier or TT172 action offsets are used.

Each point acquires its actual images using fresh camera resources. The standard learner retains every credited movement and advances the original serial. The course receipt starts with the full preassigned 96-card header. The observer boundary stops before physical launch 17, so any later continuation uses the standard course resume code and the exact earned 16-game bank.

After the branches have earned different moves, later behavior combines sensing with the experience that sensing produced. A shared incoming fork can establish a difference in what the two continuing actors did on the same ball, but it cannot isolate an immediate sensor-only effect once their learned banks have diverged.

Promotion compares directly with the same stable motor actor on regular RGB. It requires higher actual own return total, no lower median, no fewer games reaching 15, and either a positive balance of genuine matched-arrival outcomes or a longer distinct point that reproduces under full native action/referee and CAD checking. Immediate learning and frozen memory with ordinary RGB are separate controls. A verified game beyond 72 own returns is reported separately as a project-scale record.

## Screen complete. Do not advance

Outbound duty earned 115 own returns versus 108 for regular RGB, but the median fell from 4.5 to 3.5 and the longest rally was 21 versus 29. All 16 actual first arrivals matched and both actors paid the same 12. The first attained offer at every changed-control fork also had the same paid outcome. The gain came from longer or shorter later branches, not a newly rescued shared incoming ball. Neither arm made a project record. [Fixed gate decision](gate.json) · [Actual economics, results and comparisons](comparison.json)

| First 16 live starts | Stable regular RGB | Stable with outbound duty |
| --- | ---: | ---: |
| Own returns | 108 | 115 |
| Median / zeros | 4.5 / 4 | 3.5 / 4 |
| At least 5 / at least 15 / best | 8 / 2 / 29 | 6 / 5 / 21 |
| Delivered legal offers | 124 | 131 |
| Whole CPU ms/control | 23.43 | 53.02 |
| Whole CPU seconds/offer | 2.24 | 5.12 |
| Total whole CPU seconds | 277.93 | 670.58 |

The duty actor obtained 17,057 out of 25,287 scheduled dense exposures and 15,740 valid stereo observations. The measured camera-plus-fit stage cost 29.32 ms/control. The accepted TT166 bank and original course restorer verified all rows and restored serial 457 from 441 plus the 16 actual games. The complete live branch stops before game 17. No dense or warning configuration was changed in response. [Actual camera-actor tape](live.json.gz) · [Earned native checkpoint](live.npz) · [Matched regular-RGB prefix](stable-first16.json.gz)

```sh
export PYTHONPATH=.:src MUJOCO_GL=egl PYOPENGL_PLATFORM=egl
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 OMP_THREAD_LIMIT=1 LP_NUM_THREADS=1
python -m scripts.experimental.tt176_camera_duty_branch seal
nice -n 6 python -u -m scripts.experimental.tt176_camera_duty_branch first16
nice -n 6 python -u -m scripts.experimental.tt176_camera_duty_branch report
# This refuses to run without the saved native promotion receipt.
nice -n 6 python -u -m scripts.experimental.tt176_camera_duty_branch finish
```
