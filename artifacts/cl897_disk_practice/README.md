# CL897 · Two movement directions made the tilt estimate more reliable

[Protocol](PROTOCOL.md) · [Practice](../../scripts/continual/disk_practice.py) · [Capture](../../scripts/continual/disk_capture.py) · [Estimator](../../scripts/continual/disk_score.py) · [Results](results.json) · [Tests](../../tests/test_disk_practice.py)

**On 36 different simulated setups, combining the two directions put 33 within 1° with no errors above 2°. Neither motion alone passed.** This result used two separate sequences from rest, a total of 9.67 seconds. [CL898](../cl898_active_ready/README.md) evaluates a single combined sequence and actual first drops.

## What was learned

Generate 32,768 idealized pinhole views per practice condition by projecting the disk boundary as a conic at nominal encoder poses. Add errors to the shape and center, vary the mounting displacement, tilt, diameter, focal length and camera pose, and compare full variation against 45% of the camera and translation ranges. Both conditions use the same sample count and angle distribution. Use the resting disk's apparent axes to express observed motion, removing a common image rotation. Fit a quadratic ridge regression to simulated tilt labels. No backpropagation. No updates during this calibration test.

Test the fixed mapping on 12 nominal, 12 shifted and 12 shifted with large camera departures. Use CL896's actual simulated servo responses, exposure integration, image compression and detector. Both directions see the same setup. The moving observer needs the known motion phases. Only training and scoring see fixture labels. The passive ablation instead fits stationary appearance with the raw slope. The simple baseline subtracts the angle between motions inferred from the encoders and seen by the camera.

| Mean absolute error ° | Assume level | Passive | Simple | CL896 fit | Narrow practice | Broad practice | Broad worst |
|---|---:|---:|---:|---:|---:|---:|---:|
| Vertical | 1.608 | 1.547 | 1.241 | .907 | .702 | .698 | 2.30 |
| Parallel | 1.608 | 1.547 | 1.011 | .934 | .836 | .797 | 2.07 |
| Both | 1.608 | 1.547 | .767 | .853 | .524 | .511 | 1.18 |

The combined broad fit averaged .37°, .47° and .69° in panel order. The small difference from narrow practice leaves the value of broad randomization uncertain. No evidence yet on real lens distortion, missing racket images or a tilted robot base. Recorded Python CPU 41.12 s excluding Node.

```sh
python -m scripts.continual.native_batch disk_capture 0 1 2 3
python -m scripts.continual.disk_score
```
