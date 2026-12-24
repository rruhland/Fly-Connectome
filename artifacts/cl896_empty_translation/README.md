# CL896 · A deliberate empty motion revealed grip changes but could be wrong by three degrees

[Protocol](PROTOCOL.md) · [Motion](../../scripts/continual/empty_translation.cjs) · [Simulation](../../scripts/continual/empty_translation.py) · [Score](../../scripts/continual/empty_translation_score.py) · [Results](results.json) · [Diagnostic](diagnostic.json)

[CL806](../cl806_static_ambiguity/README.md) constructed opposite tilts with identical stationary views. [CL821](../cl821_ready_parallax/README.md) had no initial movement to observe on first visits. Here the robot issues a simulated 4.83 s movement before seeing a ball. One trajectory moves the disk approximately vertically. The other moves it nearly parallel to itself. Both start and end at the same reference. Peak increments were .264° and .352° per command. With no extra recorded disturbance the norm of measured joint movement summed to 14.80° and 11.97° respectively.

The eye observes the center, axes and slope of the dark racket in five MJPG images at each hold. Compare its apparent travel direction with nominal forward kinematics of quantized joint readings. Subtract the inferred camera rotation from the measured resting slope. Also fit an affine correction from 48 simulated examples including perspective and grip shifts. No arm, fingers or ball in these images. The arm base is assumed level.

| Motion and panel | Direct mean error ° | Fit mean error ° | Fit within 1° | Fit worst ° |
|---|---:|---:|---:|---:|
| Vertical, nominal | 1.33 | .54 | 21/24 | 1.23 |
| Vertical, displaced grip | 1.29 | .71 | 18/24 | 1.92 |
| Vertical, wider camera range | 1.18 | .81 | 9/12 | 3.20 |
| Parallel, nominal | .93 | .64 | 19/24 | 1.72 |
| Parallel, displaced grip | 1.03 | .71 | 16/24 | 2.26 |
| Parallel, wider camera range | 1.26 | 1.00 | 7/12 | 2.91 |

All views yielded readings. Nominal and displaced rows reuse the camera, seed and angle. On the opposing static example the vertical fit estimated +2.22° and −.59° for +2° and −2°. Parallel estimated +3.60° and +1.47°. Neither passed the action screen.

For the worst vertical case, [substituting the ideal projected outline](../../scripts/continual/disk_diagnostic.py) at the end of each hold reduced the error only from 3.20° to 3.11°. The post hoc substitution also removes exposure integration, residual flex and small off-axis rotation. Even these idealized measurements left a large error. This motivated [CL897](../cl897_disk_practice/README.md).

Use the CL775 environment and reference git object. Run the modules in a disposable checkout. Recorded Python CPU about 119 s excluding Node.

```sh
python -m scripts.continual.native_batch empty_translation 0 1 2 3
python -m scripts.continual.empty_translation_score
python -m scripts.continual.disk_diagnostic
```
